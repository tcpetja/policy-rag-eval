# policy-rag-eval Frontend

Next.js App Router (TypeScript strict + Tailwind CSS) enterprise compliance console and benchmark inspector for `policy-rag-eval`.

See the root [`README.md`](../README.md) for architecture, benchmarks, and quickstart instructions.

## Local Development

```bash
# Sync authentic evaluation results from evals/experiments/summary.json
python3 ../scripts/sync_benchmarks.py

# Install dependencies & start dev server (point to local FastAPI on port 8000)
npm install
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```
