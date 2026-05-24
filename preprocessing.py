"""
preprocessing.py
Modul preprocessing teks untuk analisis sentimen.
100% sesuai dengan pipeline preprocessing dataset.
"""

import re
import nltk
from nltk.corpus import stopwords

# Download stopwords jika belum ada
try:
    stopwords.words('indonesian')
except LookupError:
    nltk.download('stopwords', quiet=True)

NORMALIZATION_DICT = {
    # Singkatan & Slang Umum
    "yg": "yang", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "g": "tidak",
    "dgn": "dengan", "utk": "untuk", "udh": "sudah", "sdh": "sudah", "dah": "sudah",
    "blm": "belum", "bkn": "bukan", "tdk": "tidak", "tpi": "tapi", "tp": "tapi",
    "krna": "karena", "krn": "karena", "karna": "karena", "kalo": "kalau", "kl": "kalau", "klo": "kalau",
    "sy": "saya", "sya": "saya", "gw": "saya", "aku": "saya", "gue": "saya",
    "lu": "kamu", "lo": "kamu", "elu": "kamu", "km": "kamu",
    "bgt": "banget", "bgit": "banget", "bngt": "banget",
    "dlm": "dalam", "dr": "dari", "dri": "dari",
    "jg": "juga", "jga": "juga", "jgn": "jangan",
    "lbh": "lebih", "lgi": "lagi", "lg": "lagi",
    "trs": "terus", "trus": "terus",
    "bs": "bisa", "bsa": "bisa",
    "jd": "jadi", "jdi": "jadi",
    "org": "orang", "brarti": "berarti",
    "skrg": "sekarang", "sm": "sama", "ama": "sama",
    "tau": "tahu", "mnrt": "menurut",
    "pke": "pakai", "pake": "pakai",
    "thd": "terhadap", "thdp": "terhadap",
    "knp": "kenapa", "napa": "kenapa",
    "gt": "begitu", "gitu": "begitu",
    "pd": "pada", "pdhal": "padahal",
    "aja": "saja", "aj": "saja",
    "gk": "tidak", "la": "lah",
    "seurgent": "segenting",
    "jeniusga": "jenius tidak",
    "secaur": "sehancur",
    "esemkaskrg": "esemka sekarang",
    "nnjokowiante": "jokowi antek",
    "kotaduniaunt": "kota dunia untuk",
    "nnwarganet": "warganet",
    "niknsejahterakanindonesia": "ikn sejahterakan indonesia",
    "virtualniknnusantarandukungiknnusantaraniknsejahterakanindonesia": "virtual ikn nusantara dukung ikn nusantara ikn sejahterakan indonesia",
    "oligarkinnjokowi": "oligarki jokowi",
    "danannkarena": "dananya karena",
    "arsjad rasjid": "arsjad rasjid",
    "nnkotaduniauntuksemua": "maluku utara kota dunia untuk semua",
    "positivepada": "positif pada",
    "bang": "abang",
    "akal2an": "akal-akalan",
    "iknberdampakpositive": "ikn berdampak positif",
    "ndukungiknnusantara": "dukung ikn nusantara",
    "visi 20245": "visi 2045",
    "mayan": "lumayan",
    "tambah2": "tambah-tambah",
    "banxe": "bangun",
    "rapbn": "rencana anggaran pendapatan dan belanja negara",
    "bwh": "bahwa",
    "ngimpi": "mimpi",
    "markreting": "pemasaran",
    "nyanjk": "nya",
    "niscay": "niscaya",
    "dng": "dengan",
    "infr": "infrastruktur",
    "indon": "indonesia",
    "dukunikn": "dukung ikn",
    "blis": "iblis",
    "dihambur2kan": "dihambur-hamburkan",
    "perekenomian": "perekonomian",
    "smntr": "sementara",
    "iknnusantara": "ikn nusantara",
    "pembangunanikn": "pembangunan ikn",
    "jokowib": "jokowi",
    "pemeg": "pemegang",
    "superhub": "pusat utama",
    "pembangu": "pembangunan",
    "ngab": "bang",
    "kmi": "kami",
    "dpndhkan": "dipindahkan",
    "sikit": "sedikit",
    "officially": "resmi",
    "ngacir": "lari",
    "wkkk": "tertawa",
    "kantri": "negara",
    "mwhb": "mewah",
    "gaakan": "tidak akan",
    "wuuiiihhh": "wah",
    "picek": "buta",
    "r1": "ri 1",
    "dsruh": "disuruh",
    "kliatan": "kelihatan",
    "ngandelin": "mengandalkan",
    "issue": "isu",
    "itupun": "itu pun",
    "bebrbasis": "berbasis",
    "mamarika": "amerika",
    "pla": "pula",
    "ngaku2": "mengaku-ngaku",
    "sejeong": "sejong",
    "jokowow": "jokowi",
    "maok": "mau",
    "koz": "kos",
    "pkerjaan": "pekerjaan",
    "klmntn": "kalimantan",
    "kjdn": "kejadian",
    "multi effect": "efek ganda",
    "dodolan": "jualan",
    "pancasilaos": "pancasila",
    "puterajaya": "putrajaya",
    "lkkukan": "lakukan",
    "mkirin": "memikirkan",
    "doll": "jual",
    "luh": "kamu",
    "nasbung": "nasi bungkus",
    "buk": "ibu",
    "ngelunasi": "melunasi",
    "pngin": "ingin",
    "mrk": "mereka",
    "brusaha": "berusaha",
    "akeh": "banyak",
    "buu": "ibu",
    "bhw": "bahwa",
    "ngrusak": "merusak",
    "naha": "kenapa",
    "tentata": "tentara",
    "markaz": "markas",
    "lonas": "lunas",
    "mreka": "mereka",
    "prcpat": "percepat",
    "sdg": "sedang",
    "direcall": "ditarik",
    "us8": "dolar",
    "perpresentasi": "representasi",
    "pmeritah": "pemerintah",
    "bnner": "benar",
    "siy": "si",
    "ngutot": "ngotot",
    "ngemeng": "bicara",
    "tbiti": "tapi",
    "jkw": "jokowi",

    # Bahasa Inggris ke Indonesia (Kontekstual IKN)
    "city": "kota", "green": "hijau", "smart": "cerdas", "future": "masa depan",
    "forest": "hutan", "metaverse": "dunia virtual",
    "positive": "positif", "negative": "negatif",
    "concern": "khawatir", "so": "jadi", "what": "apa", "for": "untuk",
    "lockdown": "karantina wilayah", "confirm": "konfirmasi",
    "clearing": "pembersihan", "land": "lahan",
    "record": "rekam jejak", "track": "jalur",
    "impossible": "tidak mungkin", "way": "jalan", "no": "tidak",
    "urgent": "mendesak", "urgensi": "kepentingan mendesak",
    "feasible": "layak", "timing": "waktu",

    # Bahasa Daerah
    "teh": "", "mah": "",
    "piye": "bagaimana", "iki": "ini", "ae": "saja",
}

NEGATION_PREFIX_WORDS = {
    "tidak", "tak", "bukan", "jangan", "belum", "tanpa",
    "tidaklah", "bukanlah", "janganlah", "tiada", "kurang",
    "anti", "mustahil",
}

_stop_words = set(stopwords.words('indonesian'))

# Kata topik yang WAJIB dipertahankan (ibu kota = topik analisis)
WORDS_TO_KEEP = {'ibu', 'kota'}

# Hapus kata topik dan kata negasi dari stopword list
_stop_words -= WORDS_TO_KEEP
_stop_words -= NEGATION_PREFIX_WORDS

STOP_WORDS = _stop_words


def clean_text(text: str) -> str:
    """
    Membersihkan teks:
    - Hapus b'RT dan b'
    - Hapus mention (@user)
    - Hapus hashtag (#tag)
    - Hapus kata yang mengandung backslash
    - Hapus URL
    - Hapus karakter non-huruf (angka, simbol)
    - Hapus spasi berlebih
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r"b'RT", '', text)
    text = re.sub(r"b'", '', text)
    text = re.sub(r'@[A-Za-z0-9_]+', '', text)
    text = re.sub(r'#\S+', '', text)
    text = re.sub(r'\S*\\\S*', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def case_folding(text: str) -> str:
    """Mengubah teks menjadi huruf kecil (lowercase)."""
    return text.lower()


def normalize_text(text: str, kamus: dict = None) -> str:
    """Mengganti kata berdasarkan kamus normalisasi."""
    if kamus is None:
        kamus = NORMALIZATION_DICT
    words = text.split()
    normalized = [kamus.get(word, word) for word in words]
    return " ".join(normalized)


def tokenize_text(text: str) -> list:
    """Tokenisasi: memecah teks menjadi list token berdasarkan spasi."""
    return text.split()


def handle_negation(tokens):
    """
    Menggabungkan kata negasi dengan kata setelahnya menjadi satu token.
    Contoh: ['tidak', 'bagus'] -> ['tidak_bagus']
    """
    result = []
    i = 0
    while i < len(tokens):
        if tokens[i] in NEGATION_PREFIX_WORDS and i + 1 < len(tokens):
            # Gabungkan negasi + kata berikutnya menjadi satu token
            combined = tokens[i] + '_' + tokens[i + 1]
            result.append(combined)
            i += 2  # Lewati 2 token sekaligus
        else:
            result.append(tokens[i])
            i += 1
    return result


def remove_stopwords(tokens: list) -> list:
    """Hapus stopword dari list token, pertahankan kata negasi dan kata topik."""
    return [word for word in tokens if word not in STOP_WORDS]


def preprocess_single(text: str) -> tuple:
    """
    Pipeline preprocessing lengkap untuk satu kalimat.
    Urutan: Cleaning -> Case Folding -> Normalisasi -> Tokenisasi
             -> Negation Handling -> Stopword Removal

    Returns:
        tuple: (dict tahapan, str teks_bersih_final)
        dict berisi setiap tahap preprocessing untuk ditampilkan di UI.
    """
    steps = {}

    # Step 1: Cleaning
    cleaned = clean_text(text)
    steps['Cleaning'] = cleaned

    # Step 2: Case Folding
    folded = case_folding(cleaned)
    steps['Case Folding'] = folded

    # Step 3: Normalisasi
    normalized = normalize_text(folded)
    steps['Normalisasi'] = normalized

    # Step 4: Tokenisasi
    tokens = tokenize_text(normalized)
    steps['Tokenisasi'] = tokens

    # Step 5: Negation Handling
    negated_tokens = handle_negation(tokens)
    steps['Negation Handling'] = negated_tokens

    # Step 6: Stopword Removal
    final_tokens = remove_stopwords(negated_tokens)
    steps['Stopword Removal'] = final_tokens

    # Gabungkan kembali menjadi string
    final_text = " ".join(final_tokens)

    return steps, final_text


def preprocess_series(texts) -> list:
    """
    Pipeline preprocessing untuk pandas Series atau list of strings.

    Returns:
        list: list string teks yang sudah dipreprocess
    """
    results = []
    for text in texts:
        _, final_text = preprocess_single(str(text))
        results.append(final_text)
    return results
