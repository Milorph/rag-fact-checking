from . import searchengine as se
import pandas as pd
import numpy as np
from common import resource_manager
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import warnings


warnings.filterwarnings('ignore', category=RuntimeWarning)

_lgb = resource_manager.load_resource('lightgmb_final.p')

def information_retrieval(q: str, k: int):

    # print('start fetching documents from knowledged DB')
    search_result = se.search(q=q, k=30)
    if search_result is None or not search_result.evidence:

        # print('search engine returned no results')

        return None

    search_result_num = len(search_result.evidence)

    # print(f'{len(search_result.evidence)} documents are fetched')

    features = pd.DataFrame({
        'search_score': pd.Series(dtype='float'),
        'search_rank': pd.Series(dtype='int'),
        'title_overlap_ratio': pd.Series(dtype='float'),
        'title_exact_match_count': pd.Series(dtype='int'),
        'title_similarity': pd.Series(dtype='float'),
        'title_entity_match_ratio': pd.Series(dtype='float'),
        'title_number_date_match': pd.Series(dtype='int'),
        'content_overlap_ratio': pd.Series(dtype='float'),
        'content_exact_match_count': pd.Series(dtype='int'),
        'content_similarity': pd.Series(dtype='float'),
        'content_entity_match_ratio': pd.Series(dtype='float'),
        'content_number_date_match': pd.Series(dtype='int')
    })

    sentences = [None]*search_result_num

    # print('start feature extraction')
    for idx, evidence in enumerate(search_result.evidence):

        title = evidence.content.wikipedia_title
        content = evidence.content.contents

        title_evidence_sentence, title_overlap_ratio, title_exact_match_count, title_similarity, title_entity_match_ratio, title_number_date_match = _extract_features(q, title)
        content_evidence_sentence, content_overlap_ratio, content_exact_match_count, content_similarity, content_entity_match_ratio, content_number_date_match = _extract_features(q, content)

        features.loc[len(features)] = [
            evidence.score,
            idx,
            title_overlap_ratio, title_exact_match_count, title_similarity, title_entity_match_ratio, title_number_date_match,
            content_overlap_ratio, content_exact_match_count, content_similarity, content_entity_match_ratio, content_number_date_match
        ]

        sentences[idx] = content_evidence_sentence if content_evidence_sentence is not None and len(content_evidence_sentence)>0 else title_evidence_sentence

        done = '■'*idx
        left = '□'*(search_result_num-idx)

        print(f"\r\t[STEP2]:: Evidence check {done}{left}", end="")
        # print(f'\t {idx}/{len(search_result.evidence)} feature extraction done')
    
    print(f"\r\t[STEP2]:: Evidence check {'■'*search_result_num}")

    final = pd.DataFrame({
        'sentence': pd.Series(dtype='str'),
        'score': pd.Series(dtype='float')
    })
    final['sentence'] = sentences

    # print('start prediction')
    final['score'] = _lgb.predict(features)
    ranked = final.sort_values(by=['score'], ascending=False).reset_index(drop=True)
    # print('prediction done')

    return ranked['sentence'][0:k].tolist()

    
class _IR_Result:

    score: float
    sentence: str

    def __init__(self, score, sentence):

        self.score = score
        self.sentence = sentence


_encoder = SentenceTransformer('all-MiniLM-L6-v2') 
_nlp = spacy.load("en_core_web_sm")

_num_date_labels = ['DATE', 'CARDINAL', 'MONEY', 'QUANTITY']

def _extract_features(query, evidence_content):
    
    q_doc = _nlp(query)
    d_doc = _nlp(evidence_content)
    
    q_tokens = [token.text.lower() for token in q_doc if not token.is_punct and not token.is_space]
    d_tokens = [token.text.lower() for token in d_doc if not token.is_punct and not token.is_space]
    
    d_text_lower = evidence_content.lower()

    q_set = set(q_tokens)
    d_set = set(d_tokens)
    
    word_overlap_ratio = len(q_set.intersection(d_set)) / len(q_set) if len(q_tokens) > 0 else 0
    
    exact_match_count = sum(1 for w in d_tokens if w in q_set)

    q_emb = _encoder.encode([query], show_progress_bar=False)
    d_emb = _encoder.encode([evidence_content], show_progress_bar=False)
    cosine_sim = cosine_similarity(q_emb, d_emb)[0][0]

    entities = [ent.text.lower() for ent in q_doc.ents if ent.label_ not in _num_date_labels]
    numbers_dates = [ent.text.lower() for ent in q_doc.ents if ent.label_ in _num_date_labels]

    ent_match = sum(1 for ent in entities if ent in d_text_lower)
    entity_match_ratio = ent_match / len(entities) if entities else 1.0

    num_match = sum(1 for num in numbers_dates if num in d_text_lower)
    number_date_match = 1 if (num_match == len(numbers_dates) and numbers_dates) else 0

    evidence_sentence = ''
    evidence_char_cnt = 0
    max_char_cnt = 500

    sentences = [sent.text.strip() for sent in d_doc.sents if len(sent.text.strip()) > 10]
    if sentences is not None and len(sentences)>0:

        s_emb = _encoder.encode(sentences, show_progress_bar=False)
        s_cosine_sim = cosine_similarity(q_emb, s_emb)[0]

        top_s_idx_list = sorted(s_cosine_sim.argsort()[-min(3, len(sentences)):][::-1])
        top_sentences = [sentences[i] for i in top_s_idx_list]

        for sentence in top_sentences:

             char_cnt = len(sentence)
             if evidence_char_cnt+char_cnt>max_char_cnt:

                  break

             evidence_sentence = evidence_sentence + ' ' + sentence
             evidence_char_cnt += char_cnt

    return evidence_sentence, word_overlap_ratio, exact_match_count, cosine_sim, entity_match_ratio, number_date_match