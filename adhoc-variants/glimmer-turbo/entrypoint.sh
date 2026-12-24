#!/bin/sh
# The model's system prompt holds the date. Set it once per start: a date that
# changed at midnight would make every open chat be read again from the top.
# REASONING_EFFORT is only the default; a request that names an effort wins.
if [ -z "$LLAMA_API_KEY" ]; then
  echo "LLAMA_API_KEY is empty: refusing to serve without a key" >&2
  exit 1
fi
exec /app/llama-server --chat-template-kwargs \
  "{\"current_date\":\"$(date +%F)\",\"reasoning_effort\":\"${REASONING_EFFORT:-low}\"}" "$@"
