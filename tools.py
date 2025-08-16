from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import Tool
from datetime import datetime
import json
import re


def safe_filename(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def save_to_txt(data: str, filename: str = None):
    try:
        data = json.loads(data)
    except Exception:
        data = {"topic": "untitled", "content": data}

    if filename is None:
        filename = f"{safe_filename(data['topic'])}.txt"

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_text = (
        f"---- Research output -----\n" f"Timestamp: {timestamp}\n\n" f"{data}\n\n"
    )

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Data successfully saved to {filename}"


save_tool = Tool(
    name="save_text_to_file",
    func=save_to_txt,
    description="Saves structured research data to a text file",
)

search = DuckDuckGoSearchRun()
search_tool = Tool(
    name="search", func=search.run, description="Search the web for information"
)


api_wrapper = WikipediaAPIWrapper(top_k_results=5, doc_content_chars_max=100)

wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)
