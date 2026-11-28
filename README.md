# RAG Chat App

A RAG chatbot over PDF documents: FastAPI backend + Streamlit UI.

Built step by step. Status: project skeleton created.

## Deploying the backend to Vercel

`vercel.json` + `api/index.py` deploy the FastAPI backend as a serverless function.
Set `OPENAI_API_KEY` in the Vercel project settings.

**Limitations:** Vercel's filesystem is ephemeral, so the Chroma index and uploads
live in `/tmp` and are lost between cold starts. For persistence, switch to a hosted
vector DB. The Streamlit UI cannot run on Vercel; host it elsewhere (e.g. Streamlit
Community Cloud) and set `API_URL` to the Vercel backend URL.
