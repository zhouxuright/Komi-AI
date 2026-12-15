#!/bin/bash
set -e

# Set environment variable to prevent tokenizer deadlock warnings
export TOKENIZERS_PARALLELISM=false

# 512 MB 实例上，glibc 默认按 CPU 核数创建 malloc arena，会显著放大常驻内存。
# 限制为 2 个 arena 可以压住碎片化带来的增长。
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
# 单进程运行，避免 glibc/OpenMP 再按核数开线程池。
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTHONUNBUFFERED=1

# Wait for PostgreSQL to be ready. Resolve host/port from DATABASE_URL so this
# also works outside docker-compose (e.g. Render managed Postgres).
DB_HOST=$(python -c "import os,urllib.parse as u; print(u.urlparse(os.environ['DATABASE_URL']).hostname or 'localhost')")
DB_PORT=$(python -c "import os,urllib.parse as u; print(u.urlparse(os.environ['DATABASE_URL']).port or 5432)")
echo "Waiting for PostgreSQL at ${DB_HOST}:${DB_PORT}..."
while ! nc -z "$DB_HOST" "$DB_PORT"; do
  sleep 0.5
done
echo "PostgreSQL is ready!"

# Check if Firebase credentials exist, but don't create them if missing
if [ ! -z "$FIREBASE_CREDENTIALS" ] && [ ! -f "$FIREBASE_CREDENTIALS" ]; then
    echo "Warning: Firebase credentials file not found at $FIREBASE_CREDENTIALS. Continuing without Firebase credentials..."
fi



# Preload embedding models to avoid runtime issues. Small instances (512 MB)
# cannot hold torch + the models at boot, so SKIP_MODEL_PRELOAD=true falls back
# to loading them lazily on first use.
if [ "$SKIP_MODEL_PRELOAD" = "true" ]; then
    echo "Skipping embedding model preload (SKIP_MODEL_PRELOAD=true)"
else
    echo "Preloading embedding models..."
    python scripts/preload_models.py
    if [ $? -eq 0 ]; then
        echo "Models preloaded successfully!"
    else
        echo "Warning: Model preloading failed. Continuing anyway..."
    fi
fi

# Run migrations
echo "Running database migrations..."
# The migration tree has several unmerged heads, so `upgrade head` aborts with
# "Multiple head revisions are present". `upgrade heads` applies every branch.
alembic upgrade heads

# Use only 2 workers to reduce resource usage and database connection issues
WORKERS=1

# Start the application with Gunicorn.
# NOTE: --preload is deliberately NOT used. With preload the master keeps a full
# copy of the app (~360 MB) while the worker copies the pages it writes (COW),
# so a 512 MB instance ends up holding close to two copies and gets OOM-killed.
gunicorn app.main:app \
    --workers $WORKERS \
    --worker-class uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:8000 \
    --timeout 120 \
    --keep-alive 5 \
    --log-level info \
    --access-logfile - \
    --error-logfile -
