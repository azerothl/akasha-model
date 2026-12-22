"""Routing metadata and per-dossier incremental semantic state (no torch dependency)."""


def temporal(context):
    """Require two distinct messages, delivery and payment, or preceding alerts."""
    thread = context.get("thread", ())
    if len(thread) > 1 and thread[0]["text"] != thread[-1]["text"]:
        return True
    if context.get("delivery", {}).get("date") and context.get("payment", {}).get("status"):
        return True
    return bool(context.get("alert") and context.get("history", {}).get("prior_alerts_90d", 0) > 0)


class SnapshotEncoder:
    """One trusted dossier, one frozen encoder. Store only currently active embeddings."""

    def __init__(self, encode):
        self._encode = encode
        self._active = {}

    def update(self, snapshot):
        """Pass EventLog.resolve(now). Unknown values invalidate the corresponding slot."""
        # Drop revoked values even when encoding a replacement fails.
        self._active = {
            key: pair for key, pair in self._active.items() if snapshot.get(key) == pair[0]
        }
        changed = [k for k, v in snapshot.items() if v is not None and k not in self._active]
        if changed:
            texts = [snapshot[k] for k in changed]
            vectors = self._encode(texts)
            fresh = {k: (text, v) for k, text, v in zip(changed, texts, vectors, strict=True)}
            self._active.update(fresh)
        return {k: self._active[k][1] if k in self._active else None for k in snapshot}
