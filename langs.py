"""ML-QuantBench language table: the 20 ML-SpecBench languages + 10 lower-resource ones (30 total).

Columns: code, name, script, WMT24++ pair, Belebele config, Global-MMLU-Lite config, MGSM config, INCLUDE config,
aya_evaluation_suite (ISO 639-3) code. None = the benchmark does not cover that language.
"""
LANGS = [
    # code  name          script  wmt24pp   belebele    gmmlu  mgsm  include        aya
    ("en", "English", "Latn", None, "eng_Latn", "en", "en", None, "eng"),
    ("zh", "Chinese", "Hans", "zh_CN", "zho_Hans", "zh", "zh", "Chinese", "zho"),
    ("es", "Spanish", "Latn", "es_MX", "spa_Latn", "es", "es", "Spanish", "spa"),
    ("fr", "French", "Latn", "fr_FR", "fra_Latn", "fr", "fr", "French", "fra"),
    ("de", "German", "Latn", "de_DE", "deu_Latn", "de", "de", "German", "deu"),
    ("ja", "Japanese", "Jpan", "ja_JP", "jpn_Jpan", "ja", "ja", "Japanese", "jpn"),
    ("ar", "Arabic", "Arab", "ar_SA", "arb_Arab", "ar", None, "Arabic", "arb"),
    ("pt", "Portuguese", "Latn", "pt_BR", "por_Latn", "pt", None, "Portuguese", "por"),
    ("ru", "Russian", "Cyrl", "ru_RU", "rus_Cyrl", None, "ru", "Russian", "rus"),
    ("ko", "Korean", "Hang", "ko_KR", "kor_Hang", "ko", None, "Korean", "kor"),
    ("hi", "Hindi", "Deva", "hi_IN", "hin_Deva", "hi", None, "Hindi", "hin"),
    ("tr", "Turkish", "Latn", "tr_TR", "tur_Latn", None, None, "Turkish", "tur"),
    ("vi", "Vietnamese", "Latn", "vi_VN", "vie_Latn", None, None, "Vietnamese", "vie"),
    ("pl", "Polish", "Latn", "pl_PL", "pol_Latn", None, None, "Polish", "pol"),
    ("id", "Indonesian", "Latn", "id_ID", "ind_Latn", "id", None, "Indonesian", "ind"),
    ("uk", "Ukrainian", "Cyrl", "uk_UA", "ukr_Cyrl", None, None, "Ukrainian", "ukr"),
    ("da", "Danish", "Latn", "da_DK", "dan_Latn", None, None, None, "dan"),
    ("th", "Thai", "Thai", "th_TH", "tha_Thai", None, "th", None, "tha"),
    ("bn", "Bengali", "Beng", "bn_IN", "ben_Beng", "bn", "bn", "Bengali", "ben"),
    ("sw", "Swahili", "Latn", "sw_KE", "swh_Latn", "sw", "sw", None, "swh"),
    ("ta", "Tamil", "Taml", "ta_IN", "tam_Taml", None, None, "Tamil", "tam"),
    ("te", "Telugu", "Telu", "te_IN", "tel_Telu", None, "te", "Telugu", "tel"),
    ("mr", "Marathi", "Deva", "mr_IN", "mar_Deva", None, None, None, "mar"),
    ("ur", "Urdu", "Arab", "ur_PK", "urd_Arab", None, None, "Urdu", "urd"),
    ("fa", "Persian", "Arab", "fa_IR", "pes_Arab", None, None, "Persian", "pes"),
    ("he", "Hebrew", "Hebr", "he_IL", "heb_Hebr", None, None, "Hebrew", "heb"),
    ("el", "Greek", "Grek", "el_GR", "ell_Grek", None, None, "Greek", "ell"),
    ("zu", "Zulu", "Latn", "zu_ZA", "zul_Latn", None, None, None, "zul"),
    ("fil", "Filipino", "Latn", "fil_PH", "tgl_Latn", None, None, "Tagalog", "tgl"),
    ("is", "Icelandic", "Latn", "is_IS", "isl_Latn", None, None, None, "isl"),
]
KEYS = ("name", "script", "wmt", "belebele", "gmmlu", "mgsm", "include", "aya")
INFO = {row[0]: dict(zip(KEYS, row[1:])) for row in LANGS}
CODES = [row[0] for row in LANGS]
SPECBENCH = CODES[:20]  # the ML-SpecBench languages (their chat prompts are the ML-SpecBench prompt set)
