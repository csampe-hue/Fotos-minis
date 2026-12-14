"""Publicaciones e historias de Instagram para @sampepainting.

Reproduce lo que hace la skill «sampepainting-post»: a partir de las fotos de una
miniatura y unos pocos datos prepara

- el texto (caption) en inglés: hook, contexto de mesa y época, técnica, pregunta,
  menciones y hashtags;
- 10–15 hashtags ordenados de más a menos importante (los 5 primeros son el bloque
  principal, lo que quedaría al publicar desde la app del móvil);
- 3 propuestas de música según la época;
- el texto alternativo (alt text);
- 3–5 pantallas verticales 1080×1920 para la historia.

El texto se redacta con Claude si hay credenciales de la API de Anthropic
(``ANTHROPIC_API_KEY`` o ``ant auth login``); si no, con una plantilla. Los hashtags,
la música y las historias se calculan aquí, sin conexión.

Instagram en el navegador no permite añadir música ni crear historias, y la API
oficial no deja meter música: la publicación la hace Carlos (la app copia el texto y
abre Instagram). Todo se guarda en una carpeta lista para subir.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

CUENTA = "@sampepainting"
MODELO_CLAUDE = "claude-opus-5-5"
LIMITE_HOOK = 125
TAM_HISTORIA = (1080, 1920)

# --------------------------------------------------------------------------- #
# Datos de referencia (de la skill; ampliables)
# --------------------------------------------------------------------------- #

# Época → hashtags propios y música (estilo, término de búsqueda en Instagram, fragmento).
EPOCAS: dict[str, dict] = {
    "antiguedad": {
        "nombre": "Antigüedad", "scifi": False,
        "hashtags": ["#ancientwargaming", "#ancients"],
        "musica": [
            ("Orquestal épico", "epic orchestral battle", "la entrada de percusión, ~15 s"),
            ("Percusión de guerra", "war drums epic", "el crescendo de tambores, ~15 s"),
            ("Péplum clásico", "roman epic soundtrack", "el tema principal con metales, ~15 s"),
        ],
    },
    "vikingos": {
        "nombre": "Vikingos / Alta Edad Media", "scifi": False,
        "hashtags": ["#vikings", "#darkages"],
        "musica": [
            ("Folk nórdico", "nordic folk", "la entrada de voces y tambor, ~15 s"),
            ("Folk celta", "celtic war music", "la parte con gaita, ~15 s"),
            ("Tambores y cuerno", "viking war horn drums", "el toque de cuerno inicial, ~10 s"),
        ],
    },
    "medieval": {
        "nombre": "Medieval", "scifi": False,
        "hashtags": ["#medievalwargaming", "#medieval"],
        "musica": [
            ("Música antigua", "medieval music instrumental", "la melodía de laúd, ~15 s"),
            ("Gaita y tambor", "medieval bagpipe", "la entrada de gaita, ~15 s"),
            ("Coral", "gregorian chant", "el comienzo del coro, ~15 s"),
        ],
    },
    "japon": {
        "nombre": "Japón feudal", "scifi": False,
        "hashtags": ["#feudaljapan", "#samurai"],
        "musica": [
            ("Taiko", "taiko drums", "la entrada de tambores, ~15 s"),
            ("Shakuhachi", "shakuhachi flute", "la melodía de flauta, ~15 s"),
            ("Orquestal japonés", "japanese epic orchestral", "el crescendo, ~15 s"),
        ],
    },
    "renacimiento": {
        "nombre": "Tercios / s. XVI–XVII", "scifi": False,
        "hashtags": ["#pikeandshotte", "#tercios"],
        "musica": [
            ("Música renacentista", "renaissance music instrumental", "la danza inicial, ~15 s"),
            ("Tambor y pífano", "fife and drum march", "la entrada del pífano, ~15 s"),
            ("Marcha de época", "spanish renaissance march", "el estribillo, ~15 s"),
        ],
    },
    "napoleonico": {
        "nombre": "Napoleónico", "scifi": False,
        "hashtags": ["#napoleonicwargaming", "#napoleonic"],
        "musica": [
            ("Marcha militar", "napoleonic march", "la entrada de tambores, ~15 s"),
            ("Pífano y tambor", "fife and drum", "el toque inicial, ~15 s"),
            ("Clásica de la época", "beethoven symphony 3", "el arranque del primer movimiento, ~15 s"),
        ],
    },
    "colonial": {
        "nombre": "Colonial / s. XIX", "scifi": False,
        "hashtags": ["#colonialwargaming", "#americancivilwar"],
        "musica": [
            ("Marcha militar", "19th century military march", "la entrada de tambores, ~15 s"),
            ("Pífano y tambor", "fife and drum", "el toque inicial, ~15 s"),
            ("Orquestal de época", "victorian era orchestral", "el tema principal, ~15 s"),
        ],
    },
    "ww1": {
        "nombre": "Primera Guerra Mundial", "scifi": False,
        "hashtags": ["#ww1wargaming", "#greatwar"],
        "musica": [
            ("Marcha militar", "ww1 military march", "la entrada de metales, ~15 s"),
            ("Banda sonora bélica", "war cinematic soundtrack", "el crescendo, ~15 s"),
            ("Melancólica de época", "ww1 piano melancholic", "la melodía de piano, ~15 s"),
        ],
    },
    "ww2": {
        "nombre": "Segunda Guerra Mundial", "scifi": False,
        "hashtags": ["#ww2wargaming", "#ww2miniatures"],
        "musica": [
            ("Swing de los 40", "1940s swing big band", "el riff de metales, ~15 s"),
            ("Marcha", "ww2 military march", "la entrada de tambores, ~15 s"),
            ("Banda sonora bélica", "war movie soundtrack epic", "el tema principal, ~15 s"),
        ],
    },
    "moderno": {
        "nombre": "Moderno / Vietnam", "scifi": False,
        "hashtags": ["#modernwargaming", "#vietnamwar"],
        "musica": [
            ("Rock de finales de los 60", "60s rock guitar", "el riff de guitarra, ~15 s"),
            ("Tensión cinematográfica", "tension cinematic", "la subida de tensión, ~15 s"),
            ("Psicodelia", "psychedelic rock instrumental", "la entrada de batería, ~15 s"),
        ],
    },
    "scifi": {
        "nombre": "Ciencia ficción / grimdark", "scifi": True,
        "hashtags": ["#grimdark", "#scifiminiatures"],
        "musica": [
            ("Coral oscuro", "dark choir epic", "la entrada del coro, ~15 s"),
            ("Industrial / dark ambient", "dark ambient industrial", "el golpe grave inicial, ~15 s"),
            ("Synthwave oscuro", "dark synthwave", "la entrada del bajo, ~15 s"),
        ],
    },
    "fantasia": {
        "nombre": "Fantasía", "scifi": True,
        "hashtags": ["#fantasyminiatures", "#fantasywargaming"],
        "musica": [
            ("Orquestal épico", "epic fantasy orchestral", "el crescendo, ~15 s"),
            ("Folk fantástico", "fantasy folk tavern", "la melodía principal, ~15 s"),
            ("Coral oscuro", "dark choir epic", "la entrada del coro, ~15 s"),
        ],
    },
}

# Juego / reglamento / fabricante → hashtag principal. Los handles para mencionar NO
# se inventan: se escriben en el formulario y la app los recuerda (cuentas.json).
HISTORICAS = ["antiguedad", "vikingos", "medieval", "japon", "renacimiento", "napoleonico", "colonial",
              "ww1", "ww2", "moderno"]

# Reglamentos de la librería (recursos/instagram/librerias-hashtags-y-cuentas.md) con las
# épocas en que se juegan, para filtrar el desplegable. «hashtag» vacío: la librería no le
# da hashtag propio y no se inventa (el bloque principal empieza por #wargaming).
JUEGOS: dict[str, dict] = {
    # Histórico
    "hailcaesar": {"nombre": "Hail Caesar", "hashtag": "#hailcaesar",
                   "epocas": ["antiguedad", "vikingos", "medieval"]},
    "bloodonthesands": {"nombre": "Blood on the Sands", "hashtag": "#bloodonthesands", "epocas": ["antiguedad"]},
    "saga": {"nombre": "SAGA", "hashtag": "#sagawargames", "epocas": ["vikingos", "medieval"]},
    "testofhonour": {"nombre": "Test of Honour", "hashtag": "#testofhonour", "epocas": ["japon"]},
    "pikeandshotte": {"nombre": "Pike & Shotte", "hashtag": "#pikeandshotte", "epocas": ["renacimiento"]},
    "blackpowder": {"nombre": "Black Powder", "hashtag": "#blackpowder", "epocas": ["napoleonico", "colonial"]},
    "boltaction": {"nombre": "Bolt Action", "hashtag": "#boltaction", "epocas": ["ww2"]},
    "chainofcommand": {"nombre": "Chain of Command", "hashtag": "#chainofcommand", "epocas": ["ww2"]},
    "firewargame": {"nombre": "Fire! Modern Combat", "hashtag": "", "epocas": ["moderno"]},
    "ums": {"nombre": "UMS: Modern Age", "hashtag": "", "epocas": ["moderno"]},
    "incountry": {"nombre": "Incountry", "hashtag": "", "epocas": ["moderno"]},
    "blkout": {"nombre": "Blkout", "hashtag": "", "epocas": ["moderno"]},
    "haywire": {"nombre": "Haywire", "hashtag": "", "epocas": ["moderno"]},
    "perry": {"nombre": "Perry Miniatures (sin reglamento)", "hashtag": "#perryminiatures", "epocas": HISTORICAS},
    # Ciencia ficción / fantasía
    "warhammer40k": {"nombre": "Warhammer 40,000", "hashtag": "#warhammer40k", "epocas": ["scifi"]},
    "killteam": {"nombre": "Kill Team", "hashtag": "#killteam", "epocas": ["scifi"]},
    "necromunda": {"nombre": "Necromunda", "hashtag": "#necromunda", "epocas": ["scifi"]},
    "infinity": {"nombre": "Infinity", "hashtag": "#infinitythegame", "epocas": ["scifi"]},
    "starwarslegion": {"nombre": "Star Wars Legion", "hashtag": "#starwarslegion", "epocas": ["scifi"]},
    "marvelcrisisprotocol": {"nombre": "Marvel Crisis Protocol", "hashtag": "#marvelcrisisprotocol",
                             "epocas": ["scifi", "fantasia"]},
    "oldworld": {"nombre": "Warhammer: The Old World", "hashtag": "#warhammertheoldworld", "epocas": ["fantasia"]},
    "ageofsigmar": {"nombre": "Warhammer Age of Sigmar", "hashtag": "#warhammerageofsigmar", "epocas": ["fantasia"]},
    "otro": {"nombre": "Otro", "hashtag": "", "epocas": []},
}
JUEGOS_WARHAMMER = {"warhammer40k", "killteam", "necromunda", "oldworld", "ageofsigmar"}


def _sin_acentos(texto: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", texto or "") if unicodedata.category(c) != "Mn").lower()


def _epocas_de(texto: str) -> list[str]:
    """«antigüedad, vikingos» → ['antiguedad', 'vikingos']; «históricas» → todas las
    históricas; vacío o «todas» → [] (sale en todas)."""
    salida = []
    for parte in re.split(r"[,;/]+", texto or ""):
        t = _sin_acentos(parte).strip()
        if not t or t in ("todas", "todos"):
            continue
        if t.startswith("historic"):
            salida += HISTORICAS
            continue
        for k, v in EPOCAS.items():
            if t == k or t == _sin_acentos(v["nombre"]) or _sin_acentos(v["nombre"]).startswith(t):
                salida.append(k)
                break
    return list(dict.fromkeys(salida))


def reglamentos_tabla(ruta: Path | None = None) -> list[dict]:
    """Tabla «Reglamentos para la app» del .md: | Reglamento | Hashtag | Épocas | Cuenta |."""
    ruta = ruta if ruta is not None else ruta_libreria()
    try:
        texto = Path(ruta).read_text(encoding="utf-8") if ruta else ""
    except (OSError, UnicodeDecodeError):
        return []
    salida, dentro = [], False
    for linea in texto.splitlines():
        bruta = linea.strip()
        t = re.match(r"^#{1,6}\s+(.*)$", bruta)
        if t:
            dentro = _sin_acentos(t.group(1)).startswith("reglamentos para la app")
            continue
        if not dentro or not bruta.startswith("|"):
            continue
        celdas = [c.strip() for c in bruta.strip("|").split("|")]
        if len(celdas) < 3 or set(celdas[0]) <= set("-: ") or _sin_acentos(celdas[0]) == "reglamento":
            continue
        nombre = _limpiar_md(celdas[0])
        etiqueta = normalizar_hashtags(celdas[1])
        cuenta = normalizar_menciones(celdas[3] if len(celdas) > 3 else "")
        if nombre:
            salida.append({"nombre": nombre, "hashtag": etiqueta[0].lower() if etiqueta else "",
                           "epocas": _epocas_de(celdas[2]), "cuenta": cuenta[0] if cuenta else ""})
    return salida


def _clave_juego(nombre: str) -> str:
    return re.sub(r"[^a-z0-9]", "", _sin_acentos(nombre)) or "juego"


def juegos() -> dict[str, dict]:
    """Reglamentos para el desplegable. Manda la tabla «Reglamentos para la app» del .md
    (se lee cada vez, así que lo que se añada allí aparece al abrir la app); si el .md no la
    tiene, se usan los de este fichero. Los hashtags sueltos del apartado «Reglamentos» que
    no estén en ninguno se añaden también, para todas las épocas."""
    tabla = reglamentos_tabla()
    if tabla:
        salida = {}
        por_nombre = {_sin_acentos(v["nombre"]): k for k, v in JUEGOS.items()}
        for r in tabla:
            clave = por_nombre.get(_sin_acentos(r["nombre"])) or _clave_juego(r["nombre"])
            salida[clave] = r
    else:
        salida = {k: v for k, v in JUEGOS.items() if k != "otro"}
    conocidos = {v["hashtag"].lower() for v in salida.values() if v["hashtag"]}
    for h in reglamentos_libreria():
        if h.lower() not in conocidos:
            salida[h.lstrip("#").lower()] = {"nombre": h, "hashtag": h, "epocas": []}
            conocidos.add(h.lower())
    salida["otro"] = JUEGOS["otro"]
    return salida


def juegos_para(epoca: str | None, todos: bool = False) -> list[tuple[str, str]]:
    """Opciones del desplegable de reglamentos para una época (o todos)."""
    opciones = []
    for k, v in juegos().items():
        if k == "otro" or todos or not epoca or epoca in v["epocas"] or not v["epocas"]:
            opciones.append((v["nombre"], k))
    return opciones

HASHTAGS_COMUNIDAD = ["#tabletopgaming", "#paintedminiatures"]


@dataclass
class Datos:
    """Lo que la skill pregunta a Carlos (sólo lo que falte)."""

    miniatura: str = ""                 # p. ej. «Late Roman cavalry»
    fabricante: str = ""                # fabricante o escultor (nombre)
    menciones: list[str] = field(default_factory=list)   # @handles confirmados
    epoca: str = "ww2"                  # clave de EPOCAS
    juego: str = "boltaction"           # clave de JUEGOS
    juego_otro: str = ""                # nombre del reglamento si juego == "otro"
    ejercito: str = ""                  # ejército / banda / facción
    tecnicas: str = ""                  # técnicas a destacar
    pinturas: str = ""                  # marca de pintura (hashtag opcional)
    en_curso: bool = False              # trabajo en curso (WIP)
    notas: str = ""                     # cualquier otra cosa para el texto
    enfoque: str = ""                   # texto libre: temática o ideas a destacar (dirige a Claude)
    fecha: date | None = None           # día de publicación (para #wipwednesday)

    @property
    def nombre_juego(self) -> str:
        if self.juego == "otro":
            return self.juego_otro.strip()
        return juegos().get(self.juego, {}).get("nombre", "")

    @property
    def es_scifi(self) -> bool:
        return EPOCAS.get(self.epoca, {}).get("scifi", False)


@dataclass
class Publicacion:
    hook: str
    caption: str
    alt_text: str
    hashtags: list[str]
    musica: list[tuple[str, str, str]]
    formato: str
    titulos_historia: list[str]
    pregunta: str
    origen: str          # «Claude» o «plantilla»
    aviso: str = ""
    texto: str = ""      # hook + cuerpo + pregunta, sin menciones ni hashtags
    historia: list = field(default_factory=list)   # [(foto 1-based, TÍTULO, subtítulo)] que propone Claude
    encuesta: list = field(default_factory=list)   # opciones del sticker de encuesta


# --------------------------------------------------------------------------- #
# Hashtags, menciones y música
# --------------------------------------------------------------------------- #

def _etiqueta(texto: str) -> str:
    """«Vallejo Model Color» → «#vallejomodelcolor»."""
    limpio = re.sub(r"[^\wñÑ]", "", (texto or "").lower(), flags=re.UNICODE)
    return f"#{limpio}" if limpio else ""


def normalizar_menciones(texto) -> list[str]:
    """Acepta «@a, b @c» o una lista; devuelve ['@a', '@b', '@c'] sin repetidos."""
    if isinstance(texto, (list, tuple)):
        partes = [str(p) for p in texto]
    else:
        partes = re.split(r"[\s,;]+", texto or "")
    vistos, salida = set(), []
    for p in partes:
        p = p.strip().lstrip("@").strip()
        if p and re.fullmatch(r"[A-Za-z0-9._]{1,30}", p) and p.lower() not in vistos:
            vistos.add(p.lower())
            salida.append(f"@{p}")
    return salida


def hashtags(d: Datos) -> list[str]:
    """10–15 hashtags, de más a menos importante. Los 5 primeros: bloque principal."""
    info = juegos().get(d.juego) or {}
    # «Otro»: el hashtag sale del nombre que escribe Carlos. Un reglamento de la librería sin
    # hashtag propio no se inventa (el bloque principal empieza por #wargaming).
    juego = _etiqueta(d.juego_otro) if d.juego == "otro" else info.get("hashtag", "")
    if not juego.isascii():                              # «#elseñordelosanillos»: los automáticos, en inglés
        juego = ""
    if d.juego in JUEGOS_WARHAMMER:
        tercero = "#warhammercommunity"
    elif d.epoca == "fantasia":
        tercero = "#fantasyminiatures"
    elif d.es_scifi:
        tercero = "#scifiminiatures"
    else:
        tercero = "#historicalwargaming"
    principal = [
        juego or "#wargaming",
        "#28mmminiatures" if d.es_scifi else "#28mmwargaming",
        tercero,
        "#miniaturepainting",
        "#sampepainting",
    ]
    ampliado = list(EPOCAS.get(d.epoca, {}).get("hashtags", []))
    ampliado += HASHTAGS_COMUNIDAD
    # Una o varias marcas: «Vallejo, Army Painter» → #vallejo #armypainter.
    ampliado += [e for m in re.split(r"[,;/&+]|\s+(?:y|and)\s+", d.pinturas or "") if m.strip()
                 for e in [_etiqueta(m)] if e.isascii()]
    fecha = d.fecha or date.today()
    if d.en_curso and fecha.weekday() == 2:      # miércoles
        ampliado.append("#wipwednesday")
    ampliado += ["#wargaming", "#paintingminiatures"]     # los automáticos, siempre en inglés
    salida, vistos = [], set()
    for h in principal + ampliado:
        if h and h.lower() not in vistos:
            vistos.add(h.lower())
            salida.append(h)
    return salida[:MAX_AUTOMATICOS]


def musica(epoca: str) -> list[tuple[str, str, str]]:
    return list(EPOCAS.get(epoca, EPOCAS["ww2"])["musica"])


def texto_musica(opciones) -> str:
    lineas = []
    for i, (estilo, busqueda, fragmento) in enumerate(opciones, 1):
        lineas.append(f"{i}. **{estilo}** · buscar «{busqueda}» · {fragmento}")
    lineas.append("\nSugerencias: la disponibilidad depende de la biblioteca de Instagram y del país. "
                  "La música sólo se puede añadir desde la app del móvil (el editor web no lo permite).")
    return "\n".join(lineas)


def formato_publicacion(n_fotos: int) -> str:
    if n_fotos <= 0:
        return "—"
    if n_fotos == 1:
        return "Foto única"
    return f"Carrusel de {n_fotos} fotos (en el orden de la vista previa)"


# --------------------------------------------------------------------------- #
# Cuentas recordadas (handles que Carlos ha confirmado)
# --------------------------------------------------------------------------- #

def ruta_cuentas() -> Path:
    base = os.environ.get("FOTOS_MINIS_PERFILES")
    carpeta = Path(base).parent if base else Path.home() / ".fotos-minis"
    return carpeta / "cuentas_instagram.json"


def cuentas() -> dict[str, list[str]]:
    """{fabricante o reglamento: [@handles]} confirmados en publicaciones anteriores."""
    try:
        datos = json.loads(ruta_cuentas().read_text(encoding="utf-8"))
        return {str(k): normalizar_menciones(v) for k, v in datos.items()} if isinstance(datos, dict) else {}
    except (OSError, ValueError):
        return {}


def recordar_cuentas(clave: str, menciones: list[str]) -> None:
    clave = (clave or "").strip()
    if not clave or not menciones:
        return
    datos = cuentas()
    datos[clave] = normalizar_menciones(menciones)
    p = ruta_cuentas()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def menciones_recordadas(fabricante: str) -> list[str]:
    clave = (fabricante or "").strip().lower()
    if not clave:
        return []
    for k, v in cuentas().items():
        if k.lower() == clave:
            return v
    # Si no se ha usado aún, la de la librería de la app con ese nombre (o esa @cuenta).
    return [c["handle"] for c in cuentas_base()
            if c["nombre"].lower() == clave or c["nombre"].lower().startswith(clave + " ")
            or c["handle"].lower() == "@" + clave.lstrip("@")]


def _es_apartado_de_fabricantes(apartado: str) -> bool:
    a = _sin_acentos(apartado or "").lower()
    return a.startswith(("fabricantes", "disenadores", "escultores"))


def fabricantes_conocidos() -> list[tuple[str, str]]:
    """Opciones del desplegable «Fabricante o escultor»: (etiqueta, nombre).

    Salen de la librería .md (apartados de fabricantes, diseñadores 3D y escultores) y de
    los fabricantes ya usados en publicaciones anteriores. Cuando la librería sólo da la
    @cuenta (listas de diseñadores), el nombre es la propia @cuenta."""
    opciones: dict[str, tuple[str, str]] = {}
    for fab, lista in cuentas().items():
        if fab.strip():
            etiqueta = f"{fab} · {' '.join(lista)}" if lista else fab
            opciones.setdefault(fab.strip().lower(), (etiqueta, fab.strip()))
    for c in cuentas_base():
        if not _es_apartado_de_fabricantes(c.get("apartado", "")):
            continue
        nombre = c["nombre"].strip()
        if not nombre or nombre == c.get("apartado") or _es_apartado_de_fabricantes(nombre):
            nombre = c["handle"]
        etiqueta = nombre if nombre == c["handle"] else f"{nombre} · {c['handle']}"
        opciones.setdefault(nombre.lower(), (etiqueta, nombre))
    return sorted(opciones.values(), key=lambda o: o[1].lstrip("@").lower())


def menciones_de_fabricante(fabricante: str) -> tuple[list[str], bool]:
    """Cuentas a mencionar para lo escrito o elegido en «Fabricante o escultor».

    Devuelve (menciones, nueva). Si es conocido, sus cuentas guardadas o las de la librería.
    Si es nuevo, la @cuenta que se haya escrito («Bob Sculpts @bobsculpts») o, sin ella, una
    sacada del nombre («Bob Sculpts» → @bobsculpts); nueva=True para avisar de comprobarla."""
    texto = (fabricante or "").strip()
    if not texto:
        return [], False
    conocidas = menciones_recordadas(texto)
    if conocidas:
        return conocidas, False
    escritas = normalizar_menciones(_RE_MENCION.findall(texto))
    if escritas:
        nombre = _RE_MENCION.sub("", texto).strip()
        conocidas = menciones_recordadas(nombre) if nombre else []
        return normalizar_menciones(escritas + conocidas), not conocidas
    handle = re.sub(r"[^a-z0-9._]", "", _sin_acentos(texto).lower())[:30]
    return (normalizar_menciones([handle]), True) if handle else ([], False)


# --------------------------------------------------------------------------- #
# Historial: menciones y hashtags usados (para los checks de preferentes)
# --------------------------------------------------------------------------- #

MAX_AUTOMATICOS = 15         # hashtags que la app pone sola
MAX_INSTAGRAM = 30           # límite de Instagram por publicación

# Para que la lista de preferentes no salga vacía la primera vez.
HASHTAGS_COMUNES = ["#wargamer", "#miniatures", "#tabletopwargaming", "#paintingminiatures",
                    "#wargames", "#figurepainting", "#hobbystreak", "#28mmminiatures",
                    "#28mmwargaming", "#paintedminiatures"]


def ruta_historial() -> Path:
    return ruta_cuentas().with_name("historial_instagram.json")


def _historial() -> dict:
    try:
        datos = json.loads(ruta_historial().read_text(encoding="utf-8"))
        if isinstance(datos, dict):
            datos.setdefault("hashtags", {})
            datos.setdefault("menciones", {})
            return datos
    except (OSError, ValueError):
        pass
    return {"hashtags": {}, "menciones": {}}


def normalizar_hashtags(texto) -> list[str]:
    """Acepta «#a b, #c» o una lista; devuelve ['#a', '#b', '#c'] sin repetidos."""
    partes = [str(p) for p in texto] if isinstance(texto, (list, tuple)) else re.split(r"[\s,;]+", texto or "")
    vistos, salida = set(), []
    for p in partes:
        p = p.strip().lstrip("#").strip()
        if p and re.fullmatch(r"\w{1,100}", p, flags=re.UNICODE) and p.lower() not in vistos:
            vistos.add(p.lower())
            salida.append(f"#{p}")
    return salida


def registrar_uso(menciones: list[str], hashtags_usados: list[str], hashtags_a_mano: list[str],
                  momento: float | None = None) -> None:
    """Cuenta cada mención y hashtag usados y anota cuándo se añadió a mano cada hashtag."""
    import time
    momento = time.time() if momento is None else momento
    datos = _historial()
    a_mano = {h.lower() for h in hashtags_a_mano}
    for h in normalizar_hashtags(hashtags_usados):
        e = datos["hashtags"].setdefault(h.lower(), {"texto": h, "n": 0, "ultimo": 0, "mano": 0})
        e["n"] += 1
        e["ultimo"] = momento
        if h.lower() in a_mano:
            e["mano"] = momento
    for m in normalizar_menciones(menciones):
        e = datos["menciones"].setdefault(m.lower(), {"texto": m, "n": 0, "ultimo": 0})
        e["n"] += 1
        e["ultimo"] = momento
    p = ruta_historial()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def hashtags_preferentes(excluir: list[str] = (), comunes: int = 10, recientes: int = 8) -> list[str]:
    """Los más usados y los últimos añadidos a mano, sin los que ya van automáticos."""
    fuera = {h.lower() for h in excluir}
    entradas = list(_historial()["hashtags"].values())
    por_uso = [e["texto"] for e in sorted(entradas, key=lambda e: (-e["n"], -e["ultimo"]))]
    a_mano = [e["texto"] for e in sorted((e for e in entradas if e.get("mano")), key=lambda e: -e["mano"])]
    salida, vistos = [], set(fuera)

    def tomar(lista, n):
        k = 0
        for h in lista:
            if k >= n:
                break
            if h.lower() not in vistos:
                vistos.add(h.lower())
                salida.append(h)
                k += 1

    tomar(a_mano, recientes)
    tomar(por_uso + leer_libreria()[1] + HASHTAGS_COMUNES, comunes)
    return salida


def catalogo_hashtags(excluir: list[str] = ()) -> list[str]:
    """Todos los hashtags que se pueden añadir: los de la librería .md y los ya usados."""
    fuera = {h.lower() for h in excluir}
    usados = [e["texto"] for e in sorted(_historial()["hashtags"].values(), key=lambda e: -e["n"])]
    return [h for h in normalizar_hashtags(leer_libreria()[1] + usados + HASHTAGS_COMUNES)
            if h.lower() not in fuera]


RECURSOS_IG = Path(__file__).resolve().parent.parent / "recursos" / "instagram"
LIBRERIA_POR_DEFECTO = RECURSOS_IG / "librerias-hashtags-y-cuentas.md"
GUIA_POR_DEFECTO = RECURSOS_IG / "guia-publicaciones-sampepainting.md"

_RE_MENCION = re.compile(r"(?<![\w.@/])@([A-Za-z0-9._]{1,30})(?![\w@])")
_RE_HASHTAG = re.compile(r"(?<![\w&/])#(\w{2,100})", re.UNICODE)


def ruta_libreria() -> Path | None:
    """La librería elegida en la app o, si no hay ninguna, la que viene con el programa
    (recursos/instagram/librerias-hashtags-y-cuentas.md)."""
    from . import preferencias
    texto = preferencias.libreria_instagram()
    if texto:
        return Path(texto).expanduser()
    return LIBRERIA_POR_DEFECTO if LIBRERIA_POR_DEFECTO.is_file() else None


def leer_guia(ruta: Path | None = None) -> str:
    """Guía de voz y criterios (recursos/instagram/guia-publicaciones-sampepainting.md, o
    la que esté junto a la librería elegida). Se lee en cada publicación."""
    candidatas = [ruta] if ruta else []
    lib = ruta_libreria()
    if lib:
        candidatas.append(lib.with_name(GUIA_POR_DEFECTO.name))
    candidatas.append(GUIA_POR_DEFECTO)
    for c in candidatas:
        try:
            return Path(c).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError, TypeError):
            continue
    return ""


def _limpiar_md(texto: str) -> str:
    texto = re.sub(r"[*_`>\[\]]", " ", texto)
    texto = re.sub(r"^\s*([-+]|\d+[.)])\s+", "", texto)
    return re.sub(r"\s+", " ", texto).strip(" :–—-,;/·|")


def reglamentos_libreria(ruta: Path | None = None) -> list[str]:
    """Hashtags del apartado «Reglamentos» de la librería .md."""
    ruta = ruta if ruta is not None else ruta_libreria()
    try:
        texto = Path(ruta).read_text(encoding="utf-8") if ruta else ""
    except (OSError, UnicodeDecodeError):
        return []
    salida, dentro = [], False
    for linea in texto.splitlines():
        t = re.match(r"^#{1,6}\s+(.*)$", linea.strip())
        if t:
            dentro = t.group(1).lower().startswith("reglamentos")
            continue
        if dentro and not linea.strip().startswith("|"):
            salida += [f"#{x.lower()}" for x in _RE_HASHTAG.findall(linea)]
    return normalizar_hashtags(salida)


def leer_libreria(ruta: Path | None = None) -> tuple[list[dict], list[str]]:
    """Lee la librería de hashtags y cuentas (el .md que mantiene Carlos) cada vez que se
    pide, para que los cambios en el fichero se vean sin tocar la app.

    Entiende los formatos de la librería:
    - tablas «| @cuenta | Nombre | Notas |» (el nombre es la celda siguiente a la cuenta);
    - listas separadas por «·» («@a · @b (nota)»), con la categoría del apartado como nombre;
    - líneas «- Nombre: @cuenta».
    Una cuenta con «comprobar» en su línea o celda sale marcada. Los hashtags se toman de
    cualquier línea, salvo del apartado de retirados."""
    ruta = ruta if ruta is not None else ruta_libreria()
    if not ruta:
        return [], []
    try:
        texto = Path(ruta).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return [], []
    cuentas_, etiquetas, vistos = [], [], set()
    apartado, retirados, tabla_juegos = "", False, False

    def anadir(handle: str, nombre: str, comprobar: bool):
        if handle.lower() != CUENTA.lstrip("@").lower() and handle.lower() not in vistos:
            vistos.add(handle.lower())
            cuentas_.append({"nombre": nombre[:60], "handle": f"@{handle}", "comprobar": comprobar,
                             "apartado": apartado})

    for linea in texto.splitlines():
        bruta = linea.strip()
        titulo = re.match(r"^#{1,6}\s+(.*)$", bruta)
        if titulo:                           # encabezado markdown («### 2.1 Fabricantes»)
            apartado = re.sub(r"^[\d.]+\s*", "", titulo.group(1)).split("—")[0].strip()
            retirados = "retirad" in apartado.lower()
            tabla_juegos = _sin_acentos(apartado).startswith("reglamentos para la app")
            continue
        if tabla_juegos and bruta.startswith("|"):
            continue                         # la tabla de reglamentos la lee reglamentos_tabla()
        if retirados:
            continue
        if bruta.startswith("|"):
            celdas = [c.strip() for c in bruta.strip("|").split("|")]
            for k, celda in enumerate(celdas):
                m = re.fullmatch(r"\**@([A-Za-z0-9._]{1,30})\**", celda)
                if m:
                    nombre = _limpiar_md(celdas[k + 1]) if k + 1 < len(celdas) else ""
                    anadir(m.group(1), nombre, "comprobar" in bruta.lower())
        elif _RE_MENCION.search(bruta) and (bruta[:1] in "-*+@" or " · " in bruta):
            partes = [p for p in re.split(r"\s+·\s+", bruta)]
            varias = len(partes) > 1
            sub = re.match(r"^[-+]\s*\*\*([^*]+)\*\*", bruta)       # «- **Histórico:** …»
            categoria = _limpiar_md(sub.group(1)) if sub else apartado
            for parte in partes:
                for h in _RE_MENCION.findall(parte):
                    if varias or len(_RE_MENCION.findall(parte)) > 1:
                        nombre = categoria
                    else:
                        nombre = _limpiar_md(_RE_HASHTAG.sub("", _RE_MENCION.sub("", re.sub(
                            r"\([^)]*\)", "", parte))))
                        if not nombre or len(nombre) > 50:
                            nombre = categoria
                    anadir(h, nombre, "comprobar" in parte.lower())
        if not bruta.startswith("|"):        # en las tablas sólo hay ejemplos de otras cuentas
            etiquetas += [f"#{t.lower()}" for t in _RE_HASHTAG.findall(bruta)]
    return cuentas_, normalizar_hashtags(etiquetas)

def cuentas_base() -> list[dict]:
    """Cuentas de la librería .md (la elegida o la que viene con la app)."""
    return leer_libreria()[0]


def anadir_cuentas(menciones: list[str]) -> list[str]:
    """Guarda en el historial las cuentas nuevas escritas a mano (sin contar un uso).
    Devuelve las que eran nuevas."""
    conocidas = {m.lower() for m in menciones_conocidas()} | {c["handle"].lower() for c in cuentas_base()}
    nuevas = [m for m in normalizar_menciones(menciones) if m.lower() not in conocidas]
    if not nuevas:
        return []
    datos = _historial()
    for m in nuevas:
        datos["menciones"].setdefault(m.lower(), {"texto": m, "n": 0, "ultimo": 0})
    p = ruta_historial()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)
    return nuevas


def catalogo_menciones() -> list[tuple[str, str]]:
    """Opciones del desplegable: (etiqueta, @handle). Primero las más usadas; después
    las de la librería de la app y las guardadas por fabricante."""
    uso = _historial()["menciones"]
    nombres: dict[str, str] = {}
    comprobar: set[str] = set()
    for c in cuentas_base():
        nombres.setdefault(c["handle"].lower(), c["nombre"])
        if c["comprobar"] and uso.get(c["handle"].lower(), {}).get("n", 0) == 0:
            comprobar.add(c["handle"].lower())
    for fab, lista in cuentas().items():
        for m in lista:
            nombres.setdefault(m.lower(), fab)
    handles = {c["handle"].lower(): c["handle"] for c in cuentas_base()}
    handles.update({m.lower(): m for m in menciones_conocidas()})
    orden = sorted(handles, key=lambda k: (-uso.get(k, {}).get("n", 0), (nombres.get(k) or k).lower()))
    salida = []
    for k in orden:
        etiqueta = f"{nombres[k]} · {handles[k]}" if nombres.get(k) else handles[k]
        if k in comprobar:
            etiqueta += " (comprobar)"
        salida.append((etiqueta, handles[k]))
    return salida


def menciones_conocidas() -> list[str]:
    """Todas las cuentas confirmadas (por fabricante o usadas antes), las más usadas primero."""
    uso = _historial()["menciones"]
    todas = {m.lower(): m for lista in cuentas().values() for m in lista}
    todas.update({k: v["texto"] for k, v in uso.items()})
    return sorted(todas.values(), key=lambda m: (-uso.get(m.lower(), {}).get("n", 0), m.lower()))


def juntar_hashtags(*grupos, limite: int = MAX_INSTAGRAM) -> list[str]:
    return normalizar_hashtags([h for g in grupos for h in (g or [])])[:limite]


# --------------------------------------------------------------------------- #
# Texto con plantilla (sin conexión)
# --------------------------------------------------------------------------- #

def _recortar(texto: str, limite: int) -> str:
    texto = " ".join(texto.split())
    if len(texto) <= limite:
        return texto
    corte = texto[:limite - 1].rsplit(" ", 1)[0]
    return corte.rstrip(",.;:") + "…"


def _pregunta_por_defecto(d: Datos) -> str:
    if d.en_curso:
        return "What would you tackle next on this one?"
    if d.nombre_juego:
        return f"What's the one unit you never leave out of your {d.nombre_juego} lists?"
    return "Which detail would you have painted differently?"


def componer_texto(hook: str, cuerpo: list[str], pregunta: str) -> str:
    bloques = [hook.strip()] + [p.strip() for p in cuerpo if p and p.strip()]
    if pregunta.strip():
        bloques.append(pregunta.strip())
    return "\n\n".join(b for b in bloques if b)


def menciones_en_texto(texto: str) -> set[str]:
    """@cuentas (en minúsculas) que ya aparecen dentro del texto."""
    return {f"@{m.lower().rstrip('.')}" for m in _RE_MENCION.findall(texto or "")}


def menciones_finales(texto: str, menciones: list[str]) -> list[str]:
    """Lista de menciones del final sin repetidos ni las que ya salen en el texto
    (esas se quedan donde están, dentro del texto)."""
    dentro = menciones_en_texto(texto)
    return [m for m in normalizar_menciones(list(menciones or [])) if m.lower() not in dentro]


def unir_caption(texto: str, menciones: list[str], etiquetas: list[str]) -> str:
    """Texto + menciones + hashtags (separados del texto por una línea en blanco). Una
    mención que ya está en el texto no se repite en la lista del final."""
    menciones = menciones_finales(texto, menciones)
    bloques = [(texto or "").strip()]
    if menciones:
        bloques.append(" ".join(menciones))
    caption = "\n\n".join(b for b in bloques if b)
    if etiquetas:
        caption += "\n\n" + " ".join(etiquetas)
    return caption


def componer_caption(hook: str, cuerpo: list[str], pregunta: str, menciones: list[str],
                     etiquetas: list[str]) -> str:
    return unir_caption(componer_texto(hook, cuerpo, pregunta), menciones, etiquetas)


def caption_plantilla(d: Datos, n_fotos: int = 1) -> Publicacion:
    mini = d.miniatura.strip() or "my latest miniature"
    hook = _recortar(
        f"{'WIP: ' if d.en_curso else ''}{mini[0].upper() + mini[1:]}"
        + (f" for my {d.ejercito.strip()}" if d.ejercito.strip() else "")
        + (f", ready for {d.nombre_juego}." if d.nombre_juego else "."), LIMITE_HOOK)
    cuerpo = []
    if d.nombre_juego or d.ejercito:
        frase = "Painted to hit the table"
        if d.ejercito.strip():
            frase += f" with my {d.ejercito.strip()}"
        if d.nombre_juego:
            frase += f" in {d.nombre_juego}"
        cuerpo.append(frase + ".")
    if d.tecnicas.strip():
        cuerpo.append(f"On the painting side I focused on {d.tecnicas.strip().rstrip('.')}.")
    if d.fabricante.strip():
        cuerpo.append(f"Miniature by {d.fabricante.strip()}.")
    if d.notas.strip():
        cuerpo.append(d.notas.strip())
    pregunta = _pregunta_por_defecto(d)
    etiquetas = hashtags(d)
    texto = componer_texto(hook, cuerpo, pregunta)
    caption = unir_caption(texto, d.menciones, etiquetas)
    alt = _recortar(f"28mm painted miniature: {mini}"
                    + (f" ({d.ejercito.strip()})" if d.ejercito.strip() else "")
                    + ", photographed on a black studio background.", 220)
    titulo = (d.ejercito or d.miniatura or "NEW ON THE TABLE").strip().upper()
    return Publicacion(hook=hook, caption=caption, alt_text=alt, hashtags=etiquetas,
                       musica=musica(d.epoca), formato=formato_publicacion(n_fotos),
                       titulos_historia=[titulo] + [f"DETAIL {i}" for i in range(1, max(1, n_fotos))][:4],
                       pregunta=pregunta, origen="plantilla", texto=texto)


# --------------------------------------------------------------------------- #
# Texto con Claude
# --------------------------------------------------------------------------- #

GUIA = """You write Instagram captions for @sampepainting, the account of Carlos, a hobbyist who
paints and plays 28mm miniatures from historical periods and science fiction. He posts as a
painter and player, never as a brand, shop or commission painter.

Voice: first person, warm, from the gaming table and the workbench. No sales language, no
tutorial pose. 0-2 emojis at most.

Structure (all in English):
1. hook: at most 125 characters (what shows before "more"): what it is + a striking detail
   or a gaming hook.
2. body: 2-3 short paragraphs: table and period context (army/warband, ruleset, one brief
   and correct historical or lore fact; if you are not sure about a fact, leave it out), then
   1-2 first-person sentences about the technique he tried or what stands out.
3. question: a real question to the community.
Never invent Instagram handles or hashtags: they are added separately.

Also return:
- alt_text: brief English alt text describing the photos (max ~200 characters).
- story: the Instagram story that goes with the post (vertical 1080x1920 screens, studio
  background, the app draws them with the photos you choose):
  - frames: 3-5 screens (never more than the photos available). "photo" is the 1-based
    number of the photo in the order given. The first is the cover: the group photo or the
    best one, with the unit/warband name in UPPERCASE as title. Then one figure or detail per
    screen, each with a very short UPPERCASE title (1-3 words) that echoes the question of the
    post (e.g. THE SPEAR / THE SHADOW / THE SWORD), and a brief lowercase subtitle (2-6 words,
    e.g. "new on my painting table", "kunoichi with kusarigama"). Do not repeat a photo unless
    there are fewer photos than screens. Never use a photo that Carlos's notes mark as sensitive.
  - poll_options: 2-4 short options for a poll sticker on the last screen, answering the
    question of the post (e.g. the names used as titles).
- format: "single photo", "carousel" or "reel" with a short reason in Spanish if several
  photos show the same figure or unit (suggest a carousel then)."""

ESQUEMA = {
    "type": "object",
    "properties": {
        "hook": {"type": "string"},
        "body": {"type": "array", "items": {"type": "string"}},
        "question": {"type": "string"},
        "alt_text": {"type": "string"},
        "story": {
            "type": "object",
            "properties": {
                "frames": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"photo": {"type": "integer"}, "title": {"type": "string"},
                                   "subtitle": {"type": "string"}},
                    "required": ["photo", "title", "subtitle"], "additionalProperties": False}},
                "poll_options": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["frames", "poll_options"],
            "additionalProperties": False,
        },
        "format": {"type": "string"},
    },
    "required": ["hook", "body", "question", "alt_text", "story", "format"],
    "additionalProperties": False,
}


def _imagen_para_claude(ruta: str | Path, lado: int = 1568) -> dict:
    im = ImageOps.exif_transpose(Image.open(ruta)).convert("RGB")
    im.thumbnail((lado, lado))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return {"type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg",
                       "data": base64.standard_b64encode(buf.getvalue()).decode("ascii")}}


MAX_FOTOS_CLAUDE = 6         # fotos que se envían a Claude (las primeras del carrusel)


def _pedido(d: Datos, n_fotos: int, anteriores: str = "", vistas: int | None = None) -> str:
    vistas = n_fotos if vistas is None else vistas
    if vistas < n_fotos:
        lineas = [f"Photos attached: {vistas} (the first {vistas} of a {n_fotos}-photo carousel). "
                  f"Use only these {vistas} photos (numbers 1-{vistas}) for the story frames."]
    else:
        lineas = [f"Photos attached: {n_fotos}."]
    pares = [("Miniature", d.miniatura), ("Manufacturer / sculptor", d.fabricante),
             ("Period", EPOCAS.get(d.epoca, {}).get("nombre", "")), ("Ruleset", d.nombre_juego),
             ("Army / warband / faction", d.ejercito), ("Techniques to highlight", d.tecnicas),
             ("Paints used", d.pinturas), ("Work in progress", "yes" if d.en_curso else "no"),
             ("Other notes from Carlos", d.notas)]
    lineas += [f"{k}: {v.strip()}" for k, v in pares if v and v.strip()]
    if d.enfoque.strip():
        lineas.append("Carlos's direction for this post (written by him, possibly in Spanish). Use it to "
                      "choose the theme and angle of the hook, body and question, and make sure the ideas "
                      "he wants to highlight come through. Write them in your own words in English, do not "
                      "translate them literally, and still describe only what the photos show:\n"
                      + d.enfoque.strip())
    if anteriores.strip():
        lineas.append("Recent captions (vary the hook and the question, do not repeat them):\n"
                      + anteriores.strip())
    return "\n".join(lineas)


def hay_claude() -> bool:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def caption_claude(d: Datos, fotos: list[str], anteriores: str = "", cliente=None) -> Publicacion:
    """Redacta el texto con Claude mirando las fotos. Lanza excepción si no se puede."""
    import anthropic

    cliente = cliente or anthropic.Anthropic()
    enviadas = fotos[:MAX_FOTOS_CLAUDE]
    contenido = [_imagen_para_claude(f) for f in enviadas]
    contenido.append({"type": "text", "text": _pedido(d, len(fotos), anteriores, len(enviadas))})
    respuesta = cliente.messages.create(
        model=MODELO_CLAUDE,
        max_tokens=16000,
        system=_sistema(),
        output_config={"effort": "medium",
                       "format": {"type": "json_schema", "schema": ESQUEMA}},
        messages=[{"role": "user", "content": contenido}],
    )
    if respuesta.stop_reason == "refusal":
        raise RuntimeError("Claude no ha redactado el texto.")
    texto = next(b.text for b in respuesta.content if b.type == "text")
    return _publicacion_de(d, json.loads(texto), len(fotos), "Claude (API)", len(enviadas))


# --------------------------------------------------------------------------- #
# Texto con Claude Code (la suscripción de Carlos, sin clave de API)
# --------------------------------------------------------------------------- #

def _sistema() -> str:
    guia = leer_guia()
    return GUIA + (("\n\nCarlos's own guide (in Spanish). Where it differs from the rules "
                    "above, follow it:\n\n" + guia) if guia else "")


INSTALAR_CLAUDE_CODE = ("Para usarlo, instala Claude Code en Terminal con "
                        "«curl -fsSL https://claude.ai/install.sh | bash», ejecuta «claude» una vez para "
                        "iniciar sesión con tu cuenta y vuelve a preparar. Si ya lo tienes, escribe su ruta "
                        "(«which claude» en Terminal) en «Ruta de Claude Code».")


def _es_claude_code(ruta: str | Path, comprobar: bool = False) -> bool:
    """¿Es un ejecutable llamado exactamente «claude»? Con ``comprobar`` se pregunta su versión,
    para no confundirlo con la app de escritorio (Claude.app/Contents/MacOS/Claude)."""
    import subprocess
    p = Path(ruta)
    if p.name != "claude" or not p.is_file() or not os.access(p, os.X_OK):
        return False
    if not comprobar:
        return True
    try:
        r = subprocess.run([str(p), "--version"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and "claude code" in (r.stdout + r.stderr).lower()


def _claude_de_la_app_de_escritorio() -> list[Path]:
    """Copias de Claude Code que descarga la app de escritorio de Claude (la más nueva primero)."""
    casa = Path.home()
    raices = [casa / "Library/Application Support/Claude", casa / "Library/Application Support/Claude-3p",
              Path("/Applications/Claude.app/Contents"), casa / "Applications/Claude.app/Contents",
              casa / "AppData/Roaming/Claude", casa / ".config/Claude"]
    hallados = []
    for raiz in raices:
        if not raiz.is_dir():
            continue
        for actual, dirs, ficheros in os.walk(raiz):
            if Path(actual).relative_to(raiz).parts.__len__() >= 5:
                dirs[:] = []
            dirs[:] = [x for x in dirs if x not in ("node_modules", "Cache", "Code Cache", "GPUCache", "logs",
                                                   "IndexedDB", "Local Storage", "Session Storage")]
            if "claude" in ficheros:
                hallados.append(Path(actual) / "claude")
    return sorted(hallados, key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)


def buscar_claude_code() -> str | None:
    """Ruta del programa «claude» (Claude Code). La app abierta desde el Dock no hereda el
    PATH de la Terminal, así que se mira, por orden: la ruta indicada en la app, el PATH,
    las rutas de instalación habituales, el shell de inicio de sesión y la copia que trae la
    app de escritorio de Claude."""
    import glob
    import shutil
    import subprocess
    if os.environ.get("FOTOS_MINIS_CLAUDE"):
        return os.environ["FOTOS_MINIS_CLAUDE"]
    try:
        from . import preferencias
        indicada = preferencias.claude_code()
    except Exception:  # noqa: BLE001
        indicada = ""
    if indicada and _es_claude_code(Path(indicada).expanduser()):
        return str(Path(indicada).expanduser())
    encontrado = shutil.which("claude")
    if encontrado:
        return encontrado
    casa = Path.home()
    candidatos = [casa / ".local/bin/claude", casa / ".claude/local/claude", Path("/opt/homebrew/bin/claude"),
                  Path("/usr/local/bin/claude"), casa / ".npm-global/bin/claude", casa / ".bun/bin/claude",
                  casa / ".volta/bin/claude", casa / "bin/claude"]
    candidatos += [Path(p) for p in sorted(glob.glob(str(casa / ".nvm/versions/node/*/bin/claude")), reverse=True)]
    for c in candidatos:
        if _es_claude_code(c):
            return str(c)
    shell = os.environ.get("SHELL") or "/bin/zsh"
    try:
        r = subprocess.run([shell, "-lic", "command -v claude"], capture_output=True, text=True, timeout=10)
        ruta = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        if ruta and Path(ruta).is_file():
            return ruta
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    for c in _claude_de_la_app_de_escritorio():
        if _es_claude_code(c, comprobar=True):
            return str(c)
    return None


def caption_claude_code(d: Datos, fotos: list[str], anteriores: str = "", ejecutable: str | None = None,
                        ejecutar=None, timeout: int = 300) -> Publicacion:
    """Redacta el texto con Claude Code en modo no interactivo («claude -p»), con la sesión
    de la suscripción del usuario. Las fotos se pasan como JPEG reducidos en una carpeta
    temporal que Claude sólo puede leer. Lanza excepción si no se puede."""
    import subprocess
    import tempfile
    ejecutable = ejecutable or buscar_claude_code()
    if not ejecutable:
        raise FileNotFoundError("no encuentro Claude Code, el programa «claude» de la Terminal; "
                                "la app de escritorio de Claude no basta")
    ejecutar = ejecutar or subprocess.run
    with tempfile.TemporaryDirectory(prefix="fotos_minis_ig_") as tmp:
        rutas = []
        for i, f in enumerate(fotos[:MAX_FOTOS_CLAUDE], 1):
            im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
            im.thumbnail((1568, 1568))
            r = Path(tmp) / f"foto_{i:02d}.jpg"
            im.save(r, "JPEG", quality=88)
            rutas.append(str(r))
        pedido = ("Look at these photos first (read each file):\n" + "\n".join(rutas) + "\n\n"
                  + _pedido(d, len(fotos), anteriores, len(rutas))
                  + "\n\nReturn only the JSON object with the requested fields.")
        orden = [ejecutable, "-p", pedido, "--output-format", "json",
                 "--json-schema", json.dumps(ESQUEMA), "--append-system-prompt", _sistema(),
                 "--tools", "Read", "--allowedTools", "Read", "--add-dir", tmp,
                 "--permission-mode", "dontAsk"]
        r = ejecutar(orden, capture_output=True, text=True, timeout=timeout, cwd=tmp)
    if r.returncode != 0:
        detalle = (r.stderr or r.stdout or "").strip().splitlines()
        raise RuntimeError(detalle[-1][:200] if detalle else f"Claude Code terminó con código {r.returncode}")
    salida = json.loads(r.stdout)
    if salida.get("is_error"):
        raise RuntimeError(str(salida.get("result", "error de Claude Code"))[:200])
    datos = salida.get("structured_output")
    if not isinstance(datos, dict):
        texto = str(salida.get("result", ""))
        m = re.search(r"\{.*\}", texto, re.DOTALL)
        if not m:
            raise RuntimeError("Claude Code no devolvió el texto")
        datos = json.loads(m.group(0))
    return _publicacion_de(d, datos, len(fotos), "Claude Code", min(len(fotos), MAX_FOTOS_CLAUDE))


def _publicacion_de(d: Datos, r: dict, n_fotos: int, origen: str, vistas: int | None = None) -> Publicacion:
    etiquetas = hashtags(d)
    hook = str(r["hook"]).strip()
    aviso = f"El hook tiene {len(hook)} caracteres (máximo {LIMITE_HOOK})." if len(hook) > LIMITE_HOOK else ""
    texto = componer_texto(hook, list(r.get("body") or []), str(r.get("question", "")))
    historia = guion_de_claude(r, n_fotos if vistas is None else vistas)   # sólo fotos que Claude ha visto
    titulos = [t for _, t, _ in historia] or \
        [str(t).strip().upper() for t in (r.get("story_titles") or []) if str(t).strip()][:5]
    encuesta = [str(o).strip() for o in ((r.get("story") or {}).get("poll_options") or []) if str(o).strip()][:4]
    return Publicacion(hook=hook, caption=unir_caption(texto, d.menciones, etiquetas),
                       alt_text=str(r.get("alt_text", "")).strip(), hashtags=etiquetas,
                       musica=musica(d.epoca), formato=str(r.get("format", "")).strip() or formato_publicacion(n_fotos),
                       titulos_historia=titulos or [(d.ejercito or d.miniatura or "NEW ON THE TABLE").upper()],
                       pregunta=str(r.get("question", "")).strip(), origen=origen, aviso=aviso, texto=texto,
                       historia=historia, encuesta=encuesta)


def guion_de_claude(r: dict, n_fotos: int, maximo: int = 5) -> list[tuple[int, str, str]]:
    """Pantallas que propone Claude: [(foto 1-based, TÍTULO, subtítulo)], con fotos válidas."""
    salida = []
    for f in ((r.get("story") or {}).get("frames") or []):
        if not isinstance(f, dict):
            continue
        try:
            foto = int(f.get("photo", 0))
        except (TypeError, ValueError):
            continue
        titulo = str(f.get("title", "")).strip().upper()
        if 1 <= foto <= max(n_fotos, 1) and titulo:
            salida.append((foto, titulo, str(f.get("subtitle", "")).strip()))
    return salida[:maximo]


def guion_a_texto(guion: list[tuple[int, str, str]]) -> str:
    """Una línea por pantalla: «foto | TÍTULO | subtítulo» (editable en la app)."""
    return "\n".join(f"{foto} | {titulo} | {sub}".rstrip(" |") for foto, titulo, sub in guion)


def leer_guion(texto: str, n_fotos: int, maximo: int = 5) -> list[tuple[int, str, str]]:
    """Lee el guion editable. Admite «foto | TÍTULO | subtítulo» o sólo un título por línea
    (entonces la foto es la de su posición). Las fotos que ya no existen se descartan."""
    salida = []
    for i, linea in enumerate(l for l in (texto or "").splitlines() if l.strip()):
        partes = [p.strip() for p in linea.split("|")]
        if partes[0].isdigit():
            foto, resto = int(partes[0]), partes[1:]
        else:
            foto, resto = i + 1, partes
        titulo = (resto[0] if resto else "").upper()
        sub = resto[1] if len(resto) > 1 else ""
        if 1 <= foto <= n_fotos and titulo:
            salida.append((foto, titulo, sub))
    return salida[:maximo]


def prompt_para_claude_ai(d: Datos, n_fotos: int, anteriores: str = "") -> str:
    """Prompt listo para pegar en claude.ai (adjuntando las fotos) cuando no hay Claude Code.
    Pide sólo el texto: las menciones y los hashtags los pone la app."""
    return "\n\n".join([
        _sistema(),
        "---",
        _pedido(d, n_fotos, anteriores),
        "I am attaching the photos. Reply ONLY with the caption text in English, ready to paste: "
        "the hook on the first line, then the body paragraphs and the question, separated by blank "
        "lines. No mentions, no hashtags, no alt text, no comments before or after.",
    ])


def hay_clave_api() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def preparar(d: Datos, fotos: list[str], usar_claude: bool = True, anteriores: str = "") -> Publicacion:
    """Texto con Claude si se puede; si no, con plantilla (y lo dice en ``aviso``).

    Orden: la API de Anthropic sólo si hay una clave definida; si no, Claude Code de este
    ordenador (con la suscripción, sin coste aparte); si falla, plantilla y la app ofrece
    copiar un prompt para claude.ai."""
    fallos = []
    if usar_claude and fotos:
        if hay_clave_api() and hay_claude():
            try:
                return caption_claude(d, fotos, anteriores)
            except Exception as e:  # noqa: BLE001
                fallos.append(f"API: {e}")
        try:
            return caption_claude_code(d, fotos, anteriores)
        except Exception as e:  # noqa: BLE001 - sin Claude Code, sin sesión, tiempo agotado…
            fallos.append(str(e))
    p = caption_plantilla(d, len(fotos))
    if fallos:
        p.aviso = ("No se pudo usar Claude (" + "; ".join(fallos) + "). Texto hecho con plantilla: "
                   "pulsa «Copiar prompt para claude.ai» para redactarlo allí.")
        if not buscar_claude_code():
            p.aviso += " " + INSTALAR_CLAUDE_CODE
    return p


# --------------------------------------------------------------------------- #
# Historias 1080×1920
# --------------------------------------------------------------------------- #

_FUENTES_SERIF = [
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    "/Library/Fonts/Georgia Bold.ttf",
    "C:/Windows/Fonts/georgiab.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
]
_FUENTES_SANS = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def _fuente(candidatas: list[str], tam: int) -> ImageFont.ImageFont:
    for c in candidatas:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, tam)
            except OSError:
                continue
    return ImageFont.load_default(tam)


def color_acento(im: Image.Image) -> tuple[int, int, int]:
    """Color vivo de la figura: el tono más frecuente entre los píxeles saturados y
    no oscuros del centro de la foto (el fondo negro de estudio no cuenta)."""
    peq = im.convert("RGB").copy()
    peq.thumbnail((200, 200))
    w, h = peq.size
    centro = np.asarray(peq.crop((w // 6, h // 6, w - w // 6, h - h // 6)).convert("HSV")).reshape(-1, 3)
    vivos = centro[(centro[:, 1] > 90) & (centro[:, 2] > 90)]
    if len(vivos) < 20:
        return (212, 175, 55)          # dorado por defecto
    tonos = np.bincount(vivos[:, 0] // 8, minlength=32)
    mejor = int(np.argmax(tonos))
    sel = vivos[vivos[:, 0] // 8 == mejor]
    hsv = np.array([[[int(np.median(sel[:, 0])), 200, 235]]], dtype=np.uint8)
    r, g, b = Image.fromarray(hsv, "HSV").convert("RGB").getpixel((0, 0))
    return (r, g, b)


def _fondo() -> Image.Image:
    w, h = TAM_HISTORIA
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(-1, 1, w)[None, :]
    luz = 34 * np.exp(-((y - 0.45) ** 2) / 0.08 - (x ** 2) / 0.6)
    arr = np.clip(6 + luz, 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([arr] * 3), "RGB")


def _texto_centrado(dib: ImageDraw.ImageDraw, y: int, texto: str, fuente, color, ancho_max: int) -> int:
    """Dibuja centrado (reduciendo la fuente si no cabe). Devuelve la y inferior."""
    tam = fuente.size if hasattr(fuente, "size") else 40
    while tam > 20:
        caja = dib.textbbox((0, 0), texto, font=fuente)
        if caja[2] - caja[0] <= ancho_max:
            break
        tam = int(tam * 0.9)
        fuente = fuente.font_variant(size=tam) if hasattr(fuente, "font_variant") else fuente
    caja = dib.textbbox((0, 0), texto, font=fuente)
    x = (TAM_HISTORIA[0] - (caja[2] - caja[0])) // 2 - caja[0]
    dib.text((x, y - caja[1]), texto, font=fuente, fill=color)
    return y + (caja[3] - caja[1])


def pantalla_historia(foto: Image.Image, titulo: str, subtitulo: str, pie: str,
                      acento: tuple[int, int, int], hueco_encuesta: bool = False) -> Image.Image:
    w, h = TAM_HISTORIA
    lienzo = _fondo()
    dib = ImageDraw.Draw(lienzo)
    margen = 70
    # Foto a ancho completo en el centro (en la última se deja libre el tercio inferior).
    alto_max = int(h * (0.50 if hueco_encuesta else 0.62))
    foto = ImageOps.exif_transpose(foto).convert("RGB")
    escala = min(w / foto.width, alto_max / foto.height)
    foto = foto.resize((max(1, round(foto.width * escala)), max(1, round(foto.height * escala))), Image.LANCZOS)
    arriba = 380
    centro_y = arriba + (alto_max - foto.height) // 2 if hueco_encuesta else (h - foto.height) // 2 + 40
    lienzo.paste(foto, ((w - foto.width) // 2, max(arriba, centro_y)))
    y = _texto_centrado(dib, 150, titulo, _fuente(_FUENTES_SERIF, 96), (255, 255, 255), w - 2 * margen)
    if subtitulo:
        _texto_centrado(dib, y + 34, subtitulo, _fuente(_FUENTES_SANS, 44), acento, w - 2 * margen)
    y_pie = h - (720 if hueco_encuesta else 230)
    if pie:
        _texto_centrado(dib, y_pie, pie, _fuente(_FUENTES_SANS, 38), (200, 200, 200), w - 2 * margen)
    _texto_centrado(dib, y_pie + 64, CUENTA, _fuente(_FUENTES_SANS, 40), acento, w - 2 * margen)
    return lienzo


def historias(fotos: list[str], titulos: list[str], subtitulo: str = "", reglamento: str = "",
              maximo: int = 5, guion: list[tuple[int, str, str]] | None = None) -> list[Image.Image]:
    """3–5 pantallas: portada con la primera foto (la de grupo) y una por foto después.
    Con ``guion`` (lo que propone Claude) cada pantalla lleva su foto, título y subtítulo."""
    if not fotos:
        return []
    guion = [g for g in (guion or []) if 1 <= g[0] <= len(fotos)][:maximo]
    if guion:
        acento = color_acento(Image.open(fotos[guion[0][0] - 1]))
        pie = f"{reglamento} · 28mm" if reglamento else "28mm"
        return [pantalla_historia(Image.open(fotos[foto - 1]), titulo, sub or (subtitulo if i == 0 else ""),
                                  pie, acento, hueco_encuesta=(i == len(guion) - 1))
                for i, (foto, titulo, sub) in enumerate(guion)]
    imgs = [Image.open(f) for f in fotos[:maximo]]
    acento = color_acento(imgs[0])
    pie = f"{reglamento} · 28mm" if reglamento else "28mm"
    titulos = [t for t in titulos if t] or ["NEW ON THE TABLE"]
    pantallas = []
    total = len(imgs)
    for i, im in enumerate(imgs):
        titulo = titulos[i] if i < len(titulos) else titulos[-1]
        sub = subtitulo if i == 0 else ""
        pantallas.append(pantalla_historia(im, titulo, sub, pie, acento, hueco_encuesta=(i == total - 1)))
    return pantallas


def instrucciones_historia(menciones: list[str], pregunta: str, musica_elegida: str = "",
                           encuesta: list[str] | None = None) -> str:
    m = " ".join(menciones) if menciones else "(fabricante)"
    opciones = f" → {' / '.join(encuesta)}" if encuesta else ""
    return "\n".join([
        "Publícala desde la app del móvil (el navegador no permite crear historias):",
        f"1. Primera pantalla: sticker de música ({musica_elegida or 'la opción elegida para el post'}).",
        f"2. Menciones: {m}.",
        f"3. Última pantalla, sticker de encuesta: «{pregunta}»{opciones}.",
        "4. Última pantalla (tercio inferior libre): sticker de enlace a la publicación, o "
        "«Añadir publicación a tu historia» desde el avión de papel del post.",
        "Alternativa rápida: compartir el post a la historia (avión de papel → Añadir a tu historia) "
        "con sticker de música y de encuesta.",
    ])


# --------------------------------------------------------------------------- #
# Registro de publicaciones (lo ya publicado, con su enlace)
# --------------------------------------------------------------------------- #

REGISTRO_POR_DEFECTO = Path(__file__).resolve().parent.parent / "recursos" / "instagram" / "registro-publicaciones.json"


def ruta_registro() -> Path:
    return ruta_cuentas().with_name("registro_publicaciones.json")


def _leer_lista(ruta: Path) -> list[dict]:
    try:
        datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [e for e in datos if isinstance(e, dict)] if isinstance(datos, list) else []


def leer_registro() -> list[dict]:
    """Publicaciones registradas, de la más reciente a la más antigua. Incluye las que trae la
    app (la primera, Onna Bugeisha) aunque el registro del usuario aún no exista."""
    por_id: dict[str, dict] = {}
    for e in _leer_lista(REGISTRO_POR_DEFECTO) + _leer_lista(ruta_registro()):
        clave = str(e.get("id") or f"{e.get('fecha', '')}-{e.get('titulo', '')}")
        por_id[clave] = {**e, "id": clave}
    return sorted(por_id.values(), key=lambda e: (str(e.get("fecha", "")), str(e.get("id", ""))), reverse=True)


def anadir_al_registro(titulo: str, juego: str, formato: str, enlace: str = "", caption: str = "",
                       hoy: date | None = None) -> dict:
    """Añade (o actualiza, si coincide fecha y título) una publicación al registro del usuario."""
    enlace = (enlace or "").strip()
    if enlace and not enlace.startswith("https://"):
        raise ValueError("El enlace debe empezar por https://")
    fecha = (hoy or date.today()).isoformat()
    titulo = (titulo or "").strip() or "Sin título"
    base = re.sub(r"[^\w]+", "-", _sin_acentos(titulo).lower()).strip("-") or "publicacion"
    entrada = {"id": f"{fecha}-{base}", "fecha": fecha, "titulo": titulo, "juego": (juego or "").strip(),
               "formato": (formato or "").strip(), "enlace": enlace, "caption": caption or ""}
    propias = [e for e in _leer_lista(ruta_registro()) if e.get("id") != entrada["id"]]
    propias.append(entrada)
    p = ruta_registro()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(propias, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)
    return entrada


def tabla_registro(entradas: list[dict] | None = None) -> str:
    """El registro como tabla Markdown para la app."""
    entradas = leer_registro() if entradas is None else entradas
    if not entradas:
        return "Aún no hay publicaciones registradas."
    limpiar = lambda t: str(t or "").replace("|", "/").replace("\n", " ").strip()
    filas = ["| Fecha | Publicación | Juego | Formato | Enlace |", "|---|---|---|---|---|"]
    for e in entradas:
        enlace = str(e.get("enlace") or "")
        celda = f"[Abrir]({enlace})" if enlace.startswith("https://") else ""
        filas.append(f"| {limpiar(e.get('fecha'))} | {limpiar(e.get('titulo'))} | {limpiar(e.get('juego'))} | "
                     f"{limpiar(e.get('formato'))} | {celda} |")
    return "\n".join(filas)


# --------------------------------------------------------------------------- #
# Exportar
# --------------------------------------------------------------------------- #

def _nombre_carpeta(d: Datos, hoy: date | None = None) -> str:
    hoy = hoy or date.today()
    base = re.sub(r"[^\w\- ]", "", (d.miniatura or d.ejercito or "publicacion"), flags=re.UNICODE).strip()
    return f"{hoy.isoformat()} {base[:40] or 'publicacion'}"


def _id_guardado(carpeta: Path) -> str | None:
    """Identificador de la publicación guardada en ``carpeta`` (None si no hay ninguna)."""
    try:
        return str(json.loads((carpeta / "publicacion.json").read_text(encoding="utf-8")).get("id", ""))
    except (OSError, ValueError, AttributeError):
        return None


def _carpeta_para(raiz: Path, nombre: str, ident: str) -> Path:
    """La carpeta de la publicación. Si ya existe con OTRA publicación (otro ``ident``), se usa
    «nombre (2)», «nombre (3)»…, para no pisarla. Sin ``ident`` se reutiliza siempre."""
    carpeta, n = raiz / nombre, 1
    while ident:
        if not carpeta.exists() or _id_guardado(carpeta) == ident:
            break
        n += 1
        carpeta = raiz / f"{nombre} ({n})"
    return carpeta


def _ficheros_de_la_app(carpeta: Path) -> list[Path]:
    return (list(carpeta.glob("[0-9][0-9].jpg")) + list(carpeta.glob("historia_[0-9][0-9].png"))
            + [carpeta / "publicacion.txt", carpeta / "publicacion.json"])


def exportar(destino: Path, d: Datos, pub: Publicacion, fotos: list[str],
             pantallas: list[Image.Image], hoy: date | None = None, ident: str = "") -> Path:
    """Guarda todo en ``destino/Instagram/<fecha> <miniatura>/``: fotos numeradas en el
    orden del carrusel, pantallas de historia y un publicacion.txt listo para copiar.

    ``ident`` identifica la publicación preparada: volver a guardarla sustituye lo de la vez
    anterior (sin dejar fotos o pantallas viejas mezcladas), y otra publicación con el mismo
    nombre ese día va a otra carpeta. Todo se escribe primero en una carpeta temporal: si algo
    falla, lo que ya estaba guardado queda intacto. Otros ficheros del usuario no se tocan."""
    import shutil
    import tempfile
    raiz = Path(destino) / "Instagram"
    raiz.mkdir(parents=True, exist_ok=True)
    for huerfana in raiz.glob(".guardando-*"):          # de un guardado interrumpido
        shutil.rmtree(huerfana, ignore_errors=True)
    carpeta = _carpeta_para(raiz, _nombre_carpeta(d, hoy), ident)
    tmp = Path(tempfile.mkdtemp(prefix=".guardando-", dir=raiz))
    try:
        for i, f in enumerate(fotos, 1):
            im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
            im.save(tmp / f"{i:02d}.jpg", "JPEG", quality=95)
        for i, p in enumerate(pantallas, 1):
            p.save(tmp / f"historia_{i:02d}.png")
        texto = "\n".join([
            f"FORMATO: {pub.formato}",
            "",
            "CAPTION",
            "-------",
            pub.caption,
            "",
            "ALT TEXT",
            "--------",
            pub.alt_text,
            "",
            "MÚSICA (sugerencias)",
            "--------------------",
            *[f"{i}. {e} · buscar «{b}» · {fr}" for i, (e, b, fr) in enumerate(pub.musica, 1)],
            "",
            "HISTORIA",
            "--------",
            instrucciones_historia(normalizar_menciones(re.findall(r"@[\w.]+", pub.caption)), pub.pregunta),
        ])
        (tmp / "publicacion.txt").write_text(texto + "\n", encoding="utf-8")
        (tmp / "publicacion.json").write_text(
            json.dumps({"id": ident, "datos": {**asdict(d), "fecha": (d.fecha or hoy or date.today()).isoformat()},
                        "publicacion": asdict(pub)}, ensure_ascii=False, indent=2), encoding="utf-8")
        # Todo listo: se sustituyen los ficheros de la app de la vez anterior.
        carpeta.mkdir(parents=True, exist_ok=True)
        for viejo in _ficheros_de_la_app(carpeta):
            viejo.unlink(missing_ok=True)
        for nuevo in tmp.iterdir():
            nuevo.replace(carpeta / nuevo.name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return carpeta


def captions_anteriores(destino: Path, n: int = 3) -> str:
    """Hooks y preguntas de las últimas publicaciones exportadas, para no repetirlos."""
    raiz = Path(destino) / "Instagram"
    if not raiz.is_dir():
        return ""
    salida = []
    guardadas = [j for j in raiz.glob("*/publicacion.json") if not j.parent.name.startswith(".")]
    for j in sorted(guardadas, reverse=True)[:n]:
        try:
            pub = json.loads(j.read_text(encoding="utf-8"))["publicacion"]
            salida.append(f"- hook: {pub['hook']} | question: {pub['pregunta']}")
        except (OSError, ValueError, KeyError):
            continue
    return "\n".join(salida)
