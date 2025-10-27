from fastapi import FastAPI, HTTPException
from query_engine import query_documents

app = FastAPI()

@app.get("/")
def read_root():
    return {"message": "RAG Helpdesk API is running"}

@app.get("/ask/")
def ask_question(q: str):
    if not q:
        raise HTTPException(status_code=400, detail="Query parameter 'q' is required")
    
    answer = query_documents(q)
    return {"question": q, "answer": answer}