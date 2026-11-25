"""Scoped scikit-learn experiment instrumentation.

Only alters vectorizer behavior when DMC_SW_MODE=english.
The no-stopword rerun uses the unmodified scikit-learn behavior.

word analyzer: use sklearn's own ENGLISH_STOP_WORDS.
char / char_wb analyzer: remove complete English stop words from the
preprocessed text before character n-gram construction.  In sklearn,
stop_words= has no effect on char / char_wb; this is the explicit
preprocessing intervention needed for a meaningful paired experiment.
"""
import os

if os.environ.get('DMC_SW_MODE', '').strip().lower() in ('none', 'english'):
    import json
    import re
    from pathlib import Path
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

    _MODE = os.environ.get('DMC_SW_MODE', 'none').lower()
    _LOG = os.environ.get('DMC_SW_AUDIT_LOG', '')
    _original_get_stop_words = CountVectorizer.get_stop_words
    _original_build_preprocessor = CountVectorizer.build_preprocessor
    _original_build_analyzer = CountVectorizer.build_analyzer
    _is_stop = set(ENGLISH_STOP_WORDS)
    _word_re = re.compile(r'(?u)\b\w+\b')

    def _strip_english(text):
        # Keep exactly the spelling and case behavior that the parent vectorizer
        # preprocessor already produced. Casefold only for word-list matching.
        return _word_re.sub(lambda m: '' if m.group(0).lower() in _is_stop else m.group(0), text)

    def _get_stop_words(self):
        if _MODE == 'english' and getattr(self, 'analyzer', None) == 'word' and self.stop_words is None:
            return _is_stop
        return _original_get_stop_words(self)

    def _build_preprocessor(self):
        parent = _original_build_preprocessor(self)
        if _MODE == 'english' and getattr(self, 'analyzer', None) in ('char', 'char_wb') and self.stop_words is None:
            def preprocess(text):
                return _strip_english(parent(text))
            return preprocess
        return parent

    def _build_analyzer(self):
        analyzer = getattr(self, 'analyzer', None)
        explicit_stop = getattr(self, 'stop_words', None)
        if callable(analyzer):
            treatment = 'NOT_APPLIED_CUSTOM_ANALYZER'
        elif explicit_stop is not None:
            treatment = 'NOT_APPLIED_EXPLICIT_STOP_WORDS'
        elif _MODE == 'none':
            treatment = 'ORIGINAL_UNMODIFIED'
        elif analyzer == 'word':
            treatment = 'ENGLISH_WORD_FILTER'
        elif analyzer in ('char', 'char_wb'):
            treatment = 'ENGLISH_PRECHAR_FILTER'
        else:
            treatment = 'NOT_APPLIED_UNKNOWN_ANALYZER'
        if _LOG:
            try:
                item = {
                    'mode': _MODE,
                    'script': os.environ.get('DMC_SW_SCRIPT', ''),
                    'type': type(self).__name__,
                    'analyzer': str(analyzer),
                    'treatment': treatment,
                    'ngram_range': str(getattr(self, 'ngram_range', None)),
                    'max_features': getattr(self, 'max_features', None),
                    'min_df': str(getattr(self, 'min_df', None)),
                    'max_df': str(getattr(self, 'max_df', None)),
                    'stop_words_parameter': str(explicit_stop)[:70],
                    'pid': os.getpid(),
                }
                with open(_LOG, 'a', encoding='utf-8') as fh:
                    fh.write(json.dumps(item, ensure_ascii=False) + '\n')
            except Exception:
                pass
        return _original_build_analyzer(self)

    # TfidfVectorizer inherits all three from CountVectorizer. We patch
    # the parent methods, rather than replacing estimator classes, so
    # sklearn.base.clone and pipeline/grid-search behavior remain intact.
    CountVectorizer.get_stop_words = _get_stop_words
    CountVectorizer.build_preprocessor = _build_preprocessor
    CountVectorizer.build_analyzer = _build_analyzer
