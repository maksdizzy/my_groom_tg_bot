# groom-bot

Телеграм-бот «Мой жених» — тёплый виртуальный собеседник. Стиль определяется в [prompt.md](./prompt.md), LLM крутится через OpenRouter.

## Что внутри

- **aiogram 3** — Telegram
- **OpenRouter** через `openai` SDK — основная модель и эмбеддинги
- **PostgreSQL + pgvector** — изолированная история и семантический поиск на каждого `user_id`
- **Трёхслойная память** — окно последних сообщений + сжатое резюме + структурированные факты + retrieval по эмбеддингам
- **Гардрейлы** — лимит длины, базовый фильтр prompt injection, rate-limit per minute/per day

## Файлы

```
bot.py           — entrypoint, хендлеры aiogram
config.py        — env, системный промпт
db.py            — asyncpg + pgvector, изоляция по user_id, миграции
embeddings.py    — клиент OpenRouter для embeddings (bge-m3)
guardrails.py    — фильтры и rate-limit
llm.py           — основной chat + summarize_and_extract (резюме + факты)
memory.py        — сборка контекста (3 слоя) + триггер суммаризации + фоновый эмбеддинг пары
init.sql         — схема БД, включая vector extension и hnsw индекс
prompt.md        — стиль/правила бота
Dockerfile
docker-compose.yml
```

## Запуск

1. `cp .env.example .env` и заполни:
   - `TELEGRAM_BOT_TOKEN` — токен от @BotFather
   - `OPENROUTER_API_KEY` — ключ OpenRouter
   - `POSTGRES_PASSWORD` — пароль для БД
2. (опционально) поправь `OPENROUTER_MODEL` — по умолчанию `anthropic/claude-haiku-4-5`
3. `docker compose up -d --build`
4. `docker compose logs -f bot`

Бот запускается через long-polling, никаких пробросов портов не нужно.

## Команды в боте

- `/start` — приветствие
- `/reset` — стереть твою историю общения
- `/help` — справка
- любое сообщение текстом — обычный диалог

## Изоляция

Все сообщения хранятся в таблице `messages` с `user_id`. Контекст для запроса собирается строго по `user_id` пользователя. Пользователи друг друга не видят, перекрёстного контекста нет.

## Память / контекст

Память собрана из трёх независимых слоёв. На каждый ответ модель получает в system-промпте:

1. **`prompt.md`** — стиль, тон, правила.
2. **Identity** — имя пользователя (`first_name`) и `@username` из БД.
3. **Структурированные факты** (`users.facts_json`) — словарь `topic → value`, который LLM сама обновляет: `name`, `work`, `family`, `pets`, `health`, `preferences` и т. п.
4. **Резюме предыдущих разговоров** (`users.summary`) — нарративный текст ≤ `SUMMARY_MAX_CHARS` (1500).
5. **Retrieved-блок** — top-K старых фрагментов диалога, найденных через семантический поиск (pgvector + bge-m3), отфильтрованных по similarity ≥ `RETRIEVAL_MIN_SIMILARITY` и не пересекающихся с последним окном.
6. **Последние `HISTORY_WINDOW`** реплик — дословно.
7. **Текущая реплика** — то, что юзер только что написал.

### Инкрементальная суммаризация

Каждый ответ бота триггерит фоновый таск `maybe_summarize_and_extract`. Логика:
- Если общее число не-system сообщений ≤ `SUMMARIZE_AFTER` (30) — не делать ничего.
- Иначе взять все сообщения с `id > users.summary_at_msg_id` (т. е. ещё не сжатые), исключая последние `HISTORY_WINDOW`.
- Если их меньше `SUMMARIZE_EVERY` (10) — не дёргать LLM.
- Иначе позвать `llm.summarize_and_extract`, получить **JSON с `summary` и `facts`**, атомарно обновить `users.summary`, `users.facts_json` и `users.summary_at_msg_id`.

Это даёт стоимость суммаризации **O(1) на сообщение**: каждый вызов сжимает ровно ~10 новых реплик плюс предыдущее резюме, а не всю историю с нуля.

### Эмбеддинги и retrieval

После каждой пары `(user, assistant)` фоновый таск `embed_last_pair` склеивает их в чанк `"user: ...\nassistant: ..."`, вызывает OpenRouter `embeddings.create(model=EMBEDDING_MODEL)` (по умолчанию **`baai/bge-m3`**, 1024 dim, оптимизирован под русский) и пишет в `message_embeddings` с HNSW-индексом.

При входящем сообщении `build_messages` эмбеддит его и делает `search_similar` — top-`RETRIEVAL_TOP_K` чанков по cosine similarity, исключая `id` сообщений из текущего окна (чтобы не дублировать с last-N). Если совпадений нет — блок просто не вставляется.

### Размер хранилища и стоимости

| На 1000 сообщений | Объём |
|---|---|
| `messages` | ~200 КБ |
| `message_embeddings` | ~4 МБ (1000 чанков × 1024 floats × 4 байта) |
| `users.summary` | ≤ 1.5 КБ |
| `users.facts_json` | ≤ 1.5 КБ |
| Эмбеддинг-вызовы OpenRouter (bge-m3) | ~$0.001 |
| Суммаризация (новой логикой) | ~100 вызовов вместо ~1000 |

## Гардрейлы

- `MAX_MESSAGE_CHARS` (2000) — обрезка слишком длинных входящих
- `RATE_LIMIT_PER_MIN` (15) и `RATE_LIMIT_PER_DAY` (300) — учёт в таблице `rate_events`
- Регулярки против типовых попыток слить системный промпт / jailbreak
- В `prompt.md` уже зашиты правила: без токсичности, без манипуляций, бережный ответ на кризисные темы
- Поле `users.is_banned` — для ручного бана через SQL при необходимости

## Бан вручную

```sql
UPDATE users SET is_banned = TRUE WHERE user_id = 123456789;
```

## Локальный запуск без Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# в .env поставь POSTGRES_HOST=localhost, подними postgres сам
python bot.py
```
