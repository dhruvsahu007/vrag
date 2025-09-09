from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import os
from rag import RAGSystem

app = FastAPI()

rag_system = RAGSystem()

@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        file_path = f"uploads/{file.filename}"
        os.makedirs("uploads", exist_ok=True)
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        doc_id = await rag_system.process_document(file_path, file.filename)
        
        return {
            "message": "Document uploaded successfully",
            "document_id": doc_id,
            "filename": file.filename
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents/")
async def list_documents():
    try:
        documents = rag_system.get_documents()
        return {"documents": documents}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query_documents(query: dict):
    try:
        question = query.get("question", "")
        if not question:
            raise HTTPException(status_code=400, detail="Question is required")     
        response = await rag_system.query(question)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
