import pickle
from pathlib import Path


_base_path = Path(__file__).resolve().parent.parent
_resource_path = _base_path/'resource'

def load_resource(filename: str):

    try:

        with open(f'{_resource_path}/{filename}', 'rb') as f:

            return pickle.load(f)
        
    except FileNotFoundError:

        return None

def load_resources(filename_regex: str):

    filenames = [p.name for p in Path(_resource_path).glob(filename_regex)]

    return [load_resource(filename=filename) for filename in filenames]
    
def save_resource(data, filename: str):

    with open(f'{_resource_path}/{filename}', 'wb') as f:

        pickle.dump(data, f)