FROM node:24-slim AS frontend
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
# Same-origin API. Set here too, because .env.production is a hidden file that drag-and-drop uploads can lose.
RUN VITE_API_BASE= npm run build

FROM python:3.12-slim
WORKDIR /srv/koznur
RUN apt-get update && apt-get install -y --no-install-recommends curl unzip libgomp1 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r backend/requirements.txt
COPY scripts/fetch_reference_model.sh scripts/
RUN bash scripts/fetch_reference_model.sh && rm backend/models/aptos_winner/se_resnext50_32x4d.zip
COPY backend/app backend/app
COPY backend/samples/*.json backend/samples/
COPY backend/models/quality backend/models/quality
COPY backend/models/glaucoma backend/models/glaucoma
WORKDIR /srv/koznur/backend
COPY --from=frontend /ui/dist /srv/koznur/frontend/dist
RUN python -c 'from app.main import dr_model, glaucoma_model; dr_model.load(); glaucoma_model.load()'
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
