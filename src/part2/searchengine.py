import os
import requests, json
from dataclasses import dataclass


# Global variables
# override locally with: set SEARCH_ENGINE_API=https://your-tunnel.ngrok-free.dev/search
__SEARCH_ENGINE_API = os.environ.get('SEARCH_ENGINE_API', 'https://disown-washer-reggae.ngrok-free.dev/search')


# Classes
@dataclass
class SearchEvidenceContentResponse:

    id: str
    contents: str
    wikipedia_id: str
    wikipedia_title: str
    categories: str

    def __init__(self, id, contents, wikipedia_id, wikipedia_title, categories):

        self.id = id
        self.contents = contents
        self.wikipedia_id = wikipedia_id
        self.wikipedia_title = wikipedia_title
        self.categories = categories


@dataclass
class SearchEvidenceResponse:

    doc_id: str
    score: float
    content: SearchEvidenceContentResponse

    def __init__(self, doc_id, score, content):

        self.doc_id = doc_id
        self.score = score
        self.content = SearchEvidenceContentResponse(**json.loads(content)) if isinstance(content, str) else content
    

@dataclass
class SearchResponse:

    query: str
    evidence: list[SearchEvidenceResponse]

    def __init__(self, query, evidence):

        self.query = query
        self.evidence = [SearchEvidenceResponse(**item) if isinstance(item, dict) else item for item in evidence]


# Methods
def search(q: str, k: int = 5) -> SearchResponse:

    response = requests.get(__SEARCH_ENGINE_API + f'?query={q}&k={k}')

    if response.status_code == 200:

        data = response.json()

        return SearchResponse(**data)

    print(f'Error while calling search engine API:: {response.status_code}')
    
    return None