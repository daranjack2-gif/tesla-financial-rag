@echo off
REM Start ChromaDB server for tesla-financial-rag
REM Keep this window open while using index_pipeline.py or hybrid_search.py

echo Starting ChromaDB server on http://localhost:8000
echo Data directory: .\data\vectordb
echo.

python run_server.py --port 8000

pause
