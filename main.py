from fastapi import FastAPI
from routes.file_upload import router as file_upload_router
from routes.user_query import router as user_query_router
app = FastAPI()


app.include_router(file_upload_router)
app.include_router(user_query_router)

@app.get("/")
def read_root():
    return {"Hello": "World"}


