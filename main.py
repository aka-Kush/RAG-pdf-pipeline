from dotenv import load_dotenv

from src.rag.rag import rag

if __name__ == "__main__":

    load_dotenv()
    rag()
