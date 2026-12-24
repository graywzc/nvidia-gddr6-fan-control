# Ad-hoc variants

Composes for models the observer can serve that club-3090's registry does not
carry. Design: [../docs/2026-08-15-adhoc-variants.md](../docs/2026-08-15-adhoc-variants.md).

club-3090 is upstream and read-only for us — nothing here writes into that
checkout, and no path in these composes resolves inside it.

## Deploying one to aipc1

Stage the weights (~29 GB for Qwen3.8-27B FP8; `/` has 1.4 T free):

    ssh aipc1 'hf download Qwen/Qwen3.8-27B-FP8 \
      --local-dir /home/graywzc/models/hf/qwen3.8-27b-fp8'

Create the cache dirs the compose mounts:

    ssh aipc1 'sudo mkdir -p /var/lib/nvidia-gddr6-fan-control/adhoc/qwen3.8-27b/cache/torch_compile \
      /var/lib/nvidia-gddr6-fan-control/adhoc/qwen3.8-27b/cache/triton'

Copy the compose and the sidecar to /etc. (The deploy path below must stay
exactly as written — the sidecar's `compose_path` matches it character for
character. The `dual` subdirectory is just where this one happens to live;
it's the explicit `topology` field in the sidecar, not the path, that the
dashboard actually reads.)

    scp adhoc-variants/qwen3.8-27b-dual-fp8.yml aipc1:/tmp/
    scp adhoc-variants/aipc-observer-adhoc.example.json aipc1:/tmp/
    ssh aipc1 'sudo mkdir -p /etc/aipc-observer-adhoc/dual \
      && sudo mv /tmp/qwen3.8-27b-dual-fp8.yml /etc/aipc-observer-adhoc/dual/qwen3.8-27b-fp8.yml \
      && sudo mv /tmp/aipc-observer-adhoc.example.json /etc/aipc-observer-adhoc.json'

No observer restart is needed. `load_adhoc_variants` re-reads the sidecar from
disk on every catalog poll, so both a brand-new file and edits to an existing
one are picked up the same way — on the next poll. That poll runs every
`REPO_POLL_INTERVAL` (900 s = 15 min), so allow up to 15 minutes.

To see it sooner, restart the observer. Do **not** reach for
`POST /observer/api/update` as a shortcut: it wakes the poll, but it also runs
`git pull --ff-only` on the club-3090 checkout, which moves that repo's HEAD —
not something you want as a side effect of impatience.

Once it's picked up, click the `ad-hoc` row on the variant page.

`weights_path` in the sidecar and the compose's `MODEL_DIR` mount are declared
independently — `boot_model_once` builds the compose environment from
`dict(os.environ)`, so if `MODEL_DIR` is set in the observer daemon's own
environment it silently overrides the mount. Make sure `MODEL_DIR` is unset
there, or that `weights_path` equals `$MODEL_DIR/<subdir>`; otherwise the
dashboard can say "staged" while vLLM can't find the model.

## Muse Glimmer 1.5 on aipc

`aipc-observer-adhoc.aipc.json` holds two single-card variants:

| Variant | What it is |
|---|---|
| `llamacpp/muse-glimmer-1.5-30b-turbo` | [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo), a patched llama.cpp, with Meta's INT4 file |
| `strata/muse-glimmer-1.5-30b-iq3s-single-0.2.41` | club-3090's 3-bit Strata variant with the image moved to 0.2.41; the way back |

Build the image on aipc itself, because llama.cpp compiles for the CPU it is
built on. This uses about 12 cores for a few minutes and no GPU:

    docker build -t glimmer-turbo:bbd3cb7 adhoc-variants/glimmer-turbo

The weights are three files from `meta-models/Muse-Glimmer-1.5-30B-GGUF`, in
the folder `weights_path` names. Then, on aipc, install the files. The key is
copied from the running Strata container, so clients keep the one they have,
and it is never printed:

    sudo install -d /etc/aipc-observer-adhoc/llamacpp /etc/aipc-observer-adhoc/strata
    docker inspect strata-muse-glimmer-1.5-30b-iq3s-single \
      --format '{{range .Config.Env}}{{println .}}{{end}}' \
      | sed -n 's/^API_KEY=/LLAMA_API_KEY=/p' \
      | sudo install -m 600 /dev/stdin /etc/aipc-observer-adhoc/glimmer-turbo.env
    sudo test -s /etc/aipc-observer-adhoc/glimmer-turbo.env && echo "key saved"
    sudo install -m 644 adhoc-variants/glimmer-turbo/glimmer-turbo.yml /etc/aipc-observer-adhoc/llamacpp/
    sudo install -m 644 adhoc-variants/strata-glimmer-iq3s-0.2.41.yml /etc/aipc-observer-adhoc/strata/
    sudo install -m 644 adhoc-variants/aipc-observer-adhoc.aipc.json /etc/aipc-observer-adhoc.json

The server refuses to start with an empty key.

Both serve port 8020, but under different model names, so clients need the new
name after a switch: glimmer-turbo answers as `muse-glimmer-1.5-30b`.

The turbo variant thinks at `low` effort unless a request names another one
(`REASONING_EFFORT` in its compose changes that default). Strata's own default
is `xhigh`.

It also tells the model the date it was started on, and keeps saying that until
the next restart: changing it would make every open chat be read again. Clients
that state the date themselves are unaffected.

To move to a newer glimmer-turbo, change `TURBO_COMMIT` in the Dockerfile and
the image tag in both the build command and the compose.

## Verifying

From the club-3090 checkout, driving by endpoint (the uncataloged-model path
their BRING_YOUR_OWN.md prescribes):

    MODEL=qwen3.8-27b URL=http://localhost:8020 bash scripts/verify-full.sh

## When upstream catalogs the model

1. `ln -s /home/graywzc/models/hf/qwen3.8-27b-fp8 ~/projects/club-3090/models-cache/`
   — their `.gitignore` covers `models-cache/` and accounts for symlinks, so no
   29 GB copy
2. Delete the entry from `/etc/aipc-observer-adhoc.json`

The registry entry wins over a same-keyed sidecar entry even before step 2, and
the observer logs that the sidecar entry is redundant. Port 8020 and the served
name `qwen3.8-27b` do not change, so nothing downstream notices.
