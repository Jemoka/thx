"""Entry point for ``python -m contrib.autoscale``."""

# === PUBLIC CONTRACTS WITH theseus ===
# The CLI resolves Theseus chips and serializes Combobulation and DispatchSpec.
# Workers use the TPU dispatch provider, RunHandle and ranked bootstrap logs.

from contrib.autoscale.cli.app import app

if __name__ == "__main__":
    app()
