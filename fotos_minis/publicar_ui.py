"""Pantalla «Publicar en Instagram» de la interfaz (ver ``instagram.py``)."""

from __future__ import annotations

import platform
import shutil
import subprocess
import tempfile
import time
import uuid
import webbrowser
from datetime import date
from pathlib import Path
from typing import Callable

import gradio as gr

from . import instagram as ig

URL_INSTAGRAM = "https://www.instagram.com/"
EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}

# Copia en el portapapeles desde el navegador (la ventana propia puede no permitirlo:
# por eso el servidor lo copia también con pbcopy en macOS).
COPIAR_JS_VARIOS = """(texto, ...resto) => { try { navigator.clipboard.writeText(texto); } catch (e) {}
    return [texto, ...resto]; }"""


def _ruta(f) -> str:
    return f if isinstance(f, str) else getattr(f, "name", None) or getattr(f, "path", "")


def _fotos(ficheros) -> list[str]:
    salida = []
    for f in ficheros or []:
        r = _ruta(f)
        if r and Path(r).suffix.lower() in EXTENSIONES:
            salida.append(r)
    return salida


MAX_CARRUSEL = 20   # límite de Instagram por carrusel


def anadir_fotos(lista: list[str], nuevas) -> list[str]:
    """Suma fotos al final del carrusel, sin repetir y sin pasar del límite."""
    lista = list(lista or [])
    for r in _fotos(nuevas):
        if r not in lista and len(lista) < MAX_CARRUSEL:
            lista.append(r)
    return lista


def mover_foto(lista: list[str], i: int | None, paso: int) -> tuple[list[str], int | None]:
    lista = list(lista or [])
    if i is None or not 0 <= i < len(lista):
        return lista, i
    j = max(0, min(len(lista) - 1, i + paso))
    lista.insert(j, lista.pop(i))
    return lista, j


def quitar_foto(lista: list[str], i: int | None) -> tuple[list[str], int | None]:
    lista = list(lista or [])
    if i is None or not 0 <= i < len(lista):
        return lista, None
    lista.pop(i)
    return lista, (min(i, len(lista) - 1) if lista else None)


def vista_carrusel(lista: list[str], i: int | None = None):
    """Galería numerada y resumen del carrusel."""
    items = [(r, f"{k}" + (" · elegida" if k - 1 == i else "")) for k, r in enumerate(lista or [], 1)]
    n = len(items)
    if not n:
        info = "Sin fotos."
    else:
        info = f"{ig.formato_publicacion(n)}."
        if i is not None and 0 <= i < n:
            info += f" Elegida la **{i + 1}**: muévela con ◀ ▶ o quítala."
        else:
            info += " Pulsa una foto para elegirla."
        if n >= MAX_CARRUSEL:
            info += f" Instagram admite como mucho {MAX_CARRUSEL}."
    return gr.update(value=items, selected_index=i), info


def ultimas_procesadas(carpeta: Path, horas: float = 24, maximo: int = 10) -> list[str]:
    """Fotos guardadas en la carpeta de resultados en las últimas ``horas``, de la más
    antigua a la más reciente (el orden en que se procesaron)."""
    limite = time.time() - horas * 3600
    fotos = [p for p in Path(carpeta).glob("*")
             if p.is_file() and p.suffix.lower() in EXTENSIONES and p.stat().st_mtime >= limite]
    fotos.sort(key=lambda p: p.stat().st_mtime)
    return [str(p) for p in fotos[-maximo:]]


def copiar_portapapeles(texto: str) -> bool:
    try:
        if platform.system() == "Darwin":
            subprocess.run(["pbcopy"], input=texto.encode("utf-8"), check=True, timeout=5)
            return True
        if platform.system() == "Windows":
            subprocess.run(["clip"], input=texto.encode("utf-16le"), check=True, timeout=5)
            return True
        for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"]):
            if shutil.which(cmd[0]):
                subprocess.run(cmd, input=texto.encode("utf-8"), check=True, timeout=5)
                return True
    except (OSError, subprocess.SubprocessError):
        pass
    return False


def _datos(miniatura, fabricante, epoca, juego, juego_otro, ejercito, tecnicas,
           pinturas, en_curso, notas, enfoque="", menciones=()) -> ig.Datos:
    return ig.Datos(miniatura=miniatura or "", fabricante=fabricante or "",
                    menciones=ig.normalizar_menciones(list(menciones)), epoca=epoca or "ww2",
                    juego=juego or "otro", juego_otro=juego_otro or "", ejercito=ejercito or "",
                    tecnicas=tecnicas or "", pinturas=pinturas or "", en_curso=bool(en_curso),
                    notas=notas or "", enfoque=enfoque or "", fecha=date.today())


def _info_hook(texto: str) -> str:
    hook = (texto or "").strip().split("\n", 1)[0]
    n = len(hook)
    marca = "✅" if n <= ig.LIMITE_HOOK else "⚠️"
    return f"{marca} Hook: {n}/{ig.LIMITE_HOOK} caracteres (lo que se ve antes de «más»)."


def menciones_elegidas(marcadas, nuevas) -> list[str]:
    return ig.normalizar_menciones(list(marcadas or []) + ig.normalizar_menciones(nuevas))


def hashtags_elegidos(auto, preferentes, a_mano) -> list[str]:
    return ig.juntar_hashtags(auto, preferentes, ig.normalizar_hashtags(a_mano), limite=ig.MAX_INSTAGRAM)


def componer(texto, marcadas, nuevas, auto, preferentes, a_mano):
    """Caption final y recuento de hashtags (Instagram admite como mucho 30)."""
    todos = ig.juntar_hashtags(auto, preferentes, ig.normalizar_hashtags(a_mano), limite=1000)
    usados = todos[:ig.MAX_INSTAGRAM]
    caption = ig.unir_caption(texto or "", menciones_elegidas(marcadas, nuevas), usados)
    info = f"{len(usados)}/{ig.MAX_INSTAGRAM} hashtags"
    if len(todos) > ig.MAX_INSTAGRAM:
        info += f" · ⚠️ sobran {len(todos) - ig.MAX_INSTAGRAM}: se quitan los últimos"
    return caption, info


def _claude_indicada() -> str:
    from . import preferencias
    return preferencias.claude_code()


def _estado_claude_code() -> str:
    ruta = ig.buscar_claude_code()
    if ruta:
        return f"✅ Claude Code encontrado en `{ruta}`."
    return "⚠️ No encuentro Claude Code en este ordenador. " + ig.INSTALAR_CLAUDE_CODE


def _libreria_actual() -> str:
    from . import preferencias
    return preferencias.libreria_instagram()


def _info_libreria() -> str:
    ruta = ig.ruta_libreria()
    if not ruta:
        return "Sin librería: se usan las cuentas y hashtags que has ido añadiendo."
    if not ruta.is_file():
        return f"⚠️ No encuentro `{ruta}`."
    cuentas_, etiquetas = ig.leer_libreria(ruta)
    origen = " (la de la app)" if ruta == ig.LIBRERIA_POR_DEFECTO else ""
    return f"Leídas {len(cuentas_)} cuentas y {len(etiquetas)} hashtags de `{ruta.name}`{origen}."


def elegir_md() -> str | None:
    """Selector de ficheros del sistema (la app corre en el propio ordenador)."""
    try:
        if platform.system() == "Darwin":
            r = subprocess.run(["osascript", "-e", "activate", "-e",
                                'POSIX path of (choose file with prompt "Librería de hashtags y cuentas (.md)")'],
                               capture_output=True, text=True, timeout=300)
        elif shutil.which("zenity"):
            r = subprocess.run(["zenity", "--file-selection", "--file-filter=*.md"],
                               capture_output=True, text=True, timeout=300)
        else:
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() or None


def construir(carpeta_fotos: Callable[[], Path]):
    """Crea los componentes de la pantalla en el ``gr.Blocks`` actual y conecta sus eventos."""
    gr.Markdown("Prepara la publicación y la historia para **@sampepainting**: texto en inglés, "
                "hashtags, menciones, música y pantallas de historia. Tú subes las fotos en "
                "Instagram; la app te deja el texto copiado y todo guardado en una carpeta.")
    # ---------------- Fotos del carrusel: arriba, a todo el ancho ----------------
    with gr.Row(equal_height=False, elem_id="fila-carrusel"):
        with gr.Column(scale=1, min_width=300):
            subir = gr.File(file_count="multiple", file_types=["image", ".heic", ".heif"],
                            label="Añadir fotos al carrusel (se suman a las que ya hay)",
                            height=188)   # + 2 px de borde = 190, la altura de la vista del carrusel: botones alineados
            b_ultimas = gr.Button("Añadir las últimas procesadas (24 h)", size="sm")
        with gr.Column(scale=3, min_width=420):
            vista = gr.Gallery(label="Carrusel (en orden de publicación; pulsa una foto para moverla o quitarla)",
                               columns=8, rows=1, height=190, object_fit="contain", allow_preview=False,
                               elem_id="vista-carrusel")
            with gr.Row(equal_height=True):
                b_antes = gr.Button("◀ Antes", size="sm", min_width=60)
                b_despues = gr.Button("Después ▶", size="sm", min_width=60)
                b_quitar = gr.Button("Quitar", size="sm", variant="stop", min_width=60)
                b_vaciar = gr.Button("Vaciar", size="sm", min_width=60)
                info_carrusel = gr.Markdown("Sin fotos.", elem_id="info-carrusel")
    fotos = gr.State([])
    elegida = gr.State(None)
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=360):
            miniatura = gr.Textbox(label="Miniatura", placeholder="p. ej. Late Roman cavalry, Gaesatae warband…")
            fabricante = gr.Dropdown(label="Fabricante o escultor", choices=ig.fabricantes_conocidos(), value=None,
                                     allow_custom_value=True, filterable=True,
                                     info="Elige uno de la lista o escribe uno nuevo (puedes añadir su @cuenta) "
                                          "y pulsa Intro: su cuenta se añade sola a las menciones.")
            menciones_fab = gr.State([])     # menciones puestas por el fabricante elegido
            with gr.Row():
                epoca = gr.Dropdown([(v["nombre"], k) for k, v in ig.EPOCAS.items()], value="ww2",
                                    label="Época o facción")
                juego = gr.Dropdown(ig.juegos_para("ww2"), value="boltaction", label="Reglamento")
            todos_juegos = gr.Checkbox(label="Ver todos los reglamentos (sin filtrar por época)", value=False)
            juego_otro = gr.Textbox(label="Nombre del reglamento", visible=False)
            ejercito = gr.Textbox(label="Ejército / banda / facción")
            tecnicas = gr.Textbox(label="Técnicas a destacar", lines=2)
            with gr.Row():
                pinturas = gr.Textbox(label="Marca de pintura (opcional)", placeholder="p. ej. Vallejo")
                en_curso = gr.Checkbox(label="Trabajo en curso (WIP)", value=False)
            notas = gr.Textbox(label="Notas para el texto (opcional)", lines=2,
                               placeholder="Un dato, una anécdota de partida…")
            enfoque = gr.Textbox(label="Enfoque e ideas para el texto de Claude (opcional)", lines=4,
                                 placeholder="Texto libre: la temática que quieres, ideas a destacar, el tono… "
                                             "p. ej. «céntrate en el contraste del tartán con la piel; menciona "
                                             "que es mi primera banda para SAGA»",
                                 info="Claude lo usa como contexto, además de las fotos, para dirigir el "
                                      "hook, el cuerpo y la pregunta. Puedes escribirlo en español.")
            usar_claude = gr.Checkbox(label="Redactar el texto con Claude (mira las fotos)", value=True,
                                      info="Usa Claude Code de este ordenador con tu suscripción (sin clave "
                                           "de API). Si no está, usa una plantilla.")
            with gr.Accordion("Ruta de Claude Code", open=False):
                ruta_claude = gr.Textbox(label="Programa «claude» (vacío: buscarlo solo)", max_lines=1,
                                         value=_claude_indicada,
                                         placeholder="p. ej. /Users/tu_usuario/.local/bin/claude")
                estado_claude = gr.Markdown(_estado_claude_code)
            b_preparar = gr.Button("Preparar publicación", variant="primary")
            b_prompt = gr.Button("Copiar prompt para claude.ai", size="sm")
            gr.Markdown("Alternativa sin Claude Code: copia el prompt, pégalo en claude.ai adjuntando las "
                        "fotos y pega la respuesta en el cuadro «Texto».", elem_classes="nota-pequena")
            with gr.Accordion("Librería de hashtags y cuentas (.md)", open=False):
                gr.Markdown("Por defecto se usa la que viene con la app (`recursos/instagram/`). Puedes "
                            "elegir otro .md; déjalo vacío para volver a la de la app. Se vuelve a leer cada "
                            "vez que preparas una publicación o pulsas «Recargar listas», así que sus cambios "
                            "aparecen sin reinstalar nada. Si junto a ella hay una "
                            "`guia-publicaciones-sampepainting.md`, Claude la sigue al redactar.")
                with gr.Row(equal_height=True):
                    libreria = gr.Textbox(label="Fichero", value=_libreria_actual, scale=5, max_lines=1,
                                          placeholder="Escribe o pega la ruta, o pulsa Elegir…")
                    b_libreria = gr.Button("Elegir…", scale=0, min_width=90, size="sm")
                b_recargar = gr.Button("Recargar listas", size="sm")
                info_libreria = gr.Markdown(_info_libreria)
            with gr.Accordion("Registro de publicaciones", open=True):
                gr.Markdown("Cuando la publiques, pega aquí el enlace del post y guárdala en el registro.")
                with gr.Row():
                    enlace_post = gr.Textbox(label="Enlace del post", max_lines=1,
                                             placeholder="https://www.instagram.com/sampepainting/p/…")
                    titulo_post = gr.Textbox(label="Título corto", max_lines=1, placeholder="Onna Bugeisha")
                b_registro = gr.Button("Guardar en el registro", variant="primary", size="sm")
                tabla_registro = gr.Markdown(ig.tabla_registro)
        with gr.Column(scale=2, min_width=420):
            aviso = gr.Markdown()
            formato = gr.Markdown()
            texto = gr.Textbox(label="Texto (hook, contexto, técnica y pregunta; puedes editarlo)", lines=8,
                               interactive=True)
            info_hook = gr.Markdown()
            with gr.Accordion("Menciones", open=True):
                menciones_chk = gr.Dropdown(label="Cuentas a mencionar", choices=ig.catalogo_menciones(), value=[],
                                            multiselect=True, allow_custom_value=True,
                                            info="Elige de la lista o escribe una nueva (@cuenta) y pulsa Intro: "
                                                 "se guarda para la próxima vez. Sólo cuentas comprobadas; se "
                                                 "marcan solas las del fabricante. Las que ya salen en el texto "
                                                 "no se repiten al final.")
                menciones_nuevas = gr.State("")
            with gr.Accordion("Hashtags", open=True):
                tags_auto = gr.CheckboxGroup(label=f"Automáticos (máximo {ig.MAX_AUTOMATICOS}; los 5 primeros "
                                                   "son el bloque principal)", choices=[], value=[])
                tags_pref = gr.CheckboxGroup(label="Preferentes: los más usados y los últimos añadidos a mano",
                                             choices=[], value=[])
                tags_mano = gr.Dropdown(label="Añadir más hashtags (de la librería o escribiendo uno nuevo + Intro)",
                                        choices=ig.catalogo_hashtags(), value=[], multiselect=True,
                                        allow_custom_value=True)
                info_tags = gr.Markdown()
            caption = gr.Textbox(label="Publicación completa (lo que se copia)", lines=12,
                                 buttons=["copy"], interactive=False)
            alt = gr.Textbox(label="Texto alternativo (Accesibilidad)", lines=2, buttons=["copy"])
            with gr.Row():
                b_instagram = gr.Button("Copiar texto y abrir Instagram", variant="primary")
                b_guardar = gr.Button("Guardar todo en la carpeta")
            guardado = gr.Markdown()
            with gr.Accordion("Música (sólo desde la app del móvil)", open=True):
                musica = gr.Markdown()
            with gr.Accordion("Historia", open=True):
                with gr.Row():
                    titulos = gr.Textbox(label="Guion de la historia: una pantalla por línea, «foto | TÍTULO | "
                                               "subtítulo» (lo prepara Claude; puedes editarlo)", lines=5, scale=3)
                    subtitulo = gr.Textbox(label="Subtítulo de la portada (si el guion no trae uno)", lines=1,
                                           scale=1)
                b_historias = gr.Button("Rehacer la historia con este guion", size="sm")
                galeria = gr.Gallery(label="Pantallas 1080×1920 (con el guion de Claude; sin guion, portada "
                                           "con la 1.ª foto y una pantalla por foto, hasta 5)",
                                     columns=5, height=420, object_fit="contain", preview=False,
                                     interactive=False)
                instrucciones = gr.Markdown()
    pregunta = gr.State("")
    registrado = gr.State("")
    id_publicacion = gr.State("")    # cambia en cada «Preparar»: volver a guardar sustituye, otra va aparte

    campos = [miniatura, fabricante, epoca, juego, juego_otro, ejercito, tecnicas, pinturas, en_curso, notas,
              enfoque]
    seleccion = [texto, menciones_chk, menciones_nuevas, tags_auto, tags_pref, tags_mano]

    def filtrar_juegos(ep, todos, actual):
        opciones = ig.juegos_para(ep, todos)
        claves = [k for _, k in opciones]
        valor = actual if actual in claves else (claves[0] if claves else None)
        return gr.update(choices=opciones, value=valor)

    def mencion_del_juego(j, marcadas):
        cuenta = ig.juegos().get(j, {}).get("cuenta", "")
        if not cuenta or cuenta in (marcadas or []):
            return gr.skip()
        return gr.update(choices=ig.catalogo_menciones(), value=ig.normalizar_menciones(list(marcadas or []) + [cuenta]))

    def cargar_listas(marcadas=None, auto=None, a_mano=None, ep=None, todos=False, actual=None, fab=None):
        """Vuelve a leer los .md y actualiza todos los desplegables (al abrir la app, al entrar
        en la pantalla y con «Recargar listas»)."""
        return (gr.update(choices=ig.catalogo_menciones(), value=ig.normalizar_menciones(marcadas or [])),
                gr.update(choices=ig.fabricantes_conocidos(), value=fab or None),
                gr.update(choices=ig.hashtags_preferentes(excluir=auto or []), value=[]),
                gr.update(choices=ig.catalogo_hashtags(excluir=auto or []),
                          value=ig.normalizar_hashtags(a_mano or [])),
                _info_libreria(), filtrar_juegos(ep, todos, actual), ig.tabla_registro())

    def cambiar_claude(texto):
        from . import preferencias
        try:
            texto = preferencias.fijar_claude_code(texto)
        except ValueError as e:
            gr.Warning(str(e))
            return gr.skip(), _estado_claude_code()
        return texto, _estado_claude_code()

    def cambiar_libreria(texto):
        from . import preferencias
        try:
            preferencias.fijar_libreria_instagram(texto)
        except ValueError as e:
            gr.Warning(str(e))
        return _libreria_actual()

    def escoger_libreria():
        elegida = elegir_md()
        return cambiar_libreria(elegida) if elegida else gr.skip()

    def traer_ultimas(lista):
        rutas = ultimas_procesadas(carpeta_fotos())
        if not rutas:
            gr.Info("No hay fotos procesadas en las últimas 24 horas en la carpeta de guardado.")
            return gr.skip(), gr.skip(), gr.skip(), gr.skip()
        lista = anadir_fotos(lista, rutas)
        return (lista, None, *vista_carrusel(lista))

    def al_subir(lista, nuevas):
        if not nuevas:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
        lista = anadir_fotos(lista, nuevas)
        return (lista, None, *vista_carrusel(lista), None)     # vacía el cuadro de subida

    def elegir(lista, evt: gr.SelectData):
        i = evt.index if isinstance(evt.index, int) else None
        return i, vista_carrusel(lista, i)[1]

    def mover(lista, i, paso):
        lista, i = mover_foto(lista, i, paso)
        return (lista, i, *vista_carrusel(lista, i))

    def quitar(lista, i):
        lista, i = quitar_foto(lista, i)
        return (lista, i, *vista_carrusel(lista, i))

    def marcar_del_fabricante(fab, marcadas, puestas):
        """Al elegir o escribir el fabricante, sus cuentas pasan a las menciones (también si es
        nuevo). Las que puso el fabricante anterior se quitan."""
        cuentas_fab, nueva = ig.menciones_de_fabricante(fab)
        if [m.lower() for m in cuentas_fab] == [m.lower() for m in puestas or []]:
            return gr.skip(), gr.skip()
        quitar = {m.lower() for m in puestas or []} - {m.lower() for m in cuentas_fab}
        lista = [m for m in (marcadas or []) if str(m).lower() not in quitar]
        if nueva and cuentas_fab:
            gr.Info(f"Fabricante nuevo: añadido {' '.join(cuentas_fab)} a las menciones. "
                    "Comprueba que la cuenta es la correcta.")
        return (gr.update(choices=ig.catalogo_menciones(), value=ig.normalizar_menciones(lista + cuentas_fab)),
                cuentas_fab)

    def guardar_nuevas(marcadas):
        """Las cuentas escritas a mano se guardan al momento para reutilizarlas."""
        limpias = ig.normalizar_menciones(marcadas or [])
        nuevas = ig.anadir_cuentas(limpias)
        if not nuevas and limpias == list(marcadas or []):
            return gr.skip()
        if nuevas:
            gr.Info(f"Guardada para la próxima vez: {' '.join(nuevas)}")
        return gr.update(choices=ig.catalogo_menciones(), value=limpias)

    def hacer_pantallas(rutas, lista_titulos, sub, *valores):
        """Pantallas de la historia a partir de las fotos del carrusel (como la skill):
        portada con la primera y una por foto, hasta 5. Sin títulos escritos, se usan el
        ejército o la miniatura para la portada y «DETAIL n» para las demás."""
        d = _datos(*valores)
        rutas = _fotos(rutas)
        if not rutas:
            return []
        guion = ig.leer_guion(lista_titulos, len(rutas))
        titulos_ = [(d.ejercito or d.miniatura or "NEW ON THE TABLE").strip().upper()] + \
                   [f"DETAIL {k}" for k in range(1, min(len(rutas), 5))]
        sub = sub or d.ejercito or d.nombre_juego or ""
        pantallas = ig.historias(rutas, titulos_, sub, d.nombre_juego, guion=guion)
        tmp = Path(tempfile.mkdtemp(prefix="historia_"))
        rutas_png = []
        for i, p in enumerate(pantallas, 1):
            r = tmp / f"historia_{i:02d}.png"
            p.save(r)
            rutas_png.append(str(r))
        return rutas_png

    def preparar(ficheros, claude, marcadas, nuevas, *valores, progress=gr.Progress()):
        rutas = _fotos(ficheros)
        if not rutas:
            raise gr.Error("Añade al menos una foto.")
        menc = menciones_elegidas(marcadas, nuevas)
        d = _datos(*valores, menciones=menc)
        progress(0.1, desc="Redactando el texto…" if claude else "Preparando…")
        pub = ig.preparar(d, rutas, usar_claude=claude, anteriores=ig.captions_anteriores(carpeta_fotos()))
        progress(0.7, desc="Creando las pantallas de la historia…")
        sub = d.ejercito or d.nombre_juego or ""
        titulos_txt = ig.guion_a_texto(pub.historia) if pub.historia else "\n".join(pub.titulos_historia)
        pngs = hacer_pantallas(rutas, titulos_txt, sub, *valores)
        aviso_txt = f"⚠️ {pub.aviso}" if pub.aviso else f"Texto redactado con {pub.origen}."
        pref = ig.hashtags_preferentes(excluir=pub.hashtags)
        cap, info = componer(pub.texto, marcadas, nuevas, pub.hashtags, [], [])
        return (aviso_txt, f"**Formato:** {pub.formato}", pub.texto, _info_hook(pub.texto),
                gr.update(choices=pub.hashtags, value=pub.hashtags), gr.update(choices=pref, value=[]),
                gr.update(choices=ig.catalogo_hashtags(excluir=pub.hashtags + pref), value=[]),
                cap, info, pub.alt_text, ig.texto_musica(pub.musica), titulos_txt, sub, pngs,
                ig.instrucciones_historia(menc, pub.pregunta, encuesta=pub.encuesta), pub.pregunta, "",
                gr.update(choices=ig.catalogo_menciones(), value=menc), "",   # nueva publicación: aún sin registrar
                uuid.uuid4().hex)

    def registrar(cap, ya, fab, marcadas, nuevas, auto, pref, a_mano):
        """Guarda en el historial menciones y hashtags usados (una vez por publicación: aunque
        se edite el texto y se vuelva a copiar o guardar, no se cuentan de nuevo hasta que se
        prepare otra publicación)."""
        if not cap or ya:
            return ya
        menc = menciones_elegidas(marcadas, nuevas)
        ig.registrar_uso(menc, hashtags_elegidos(auto, pref, a_mano), ig.normalizar_hashtags(a_mano))
        ig.recordar_cuentas(fab, menc)
        return cap

    def copiar_prompt(lista, *valores):
        d = _datos(*valores)
        prompt = ig.prompt_para_claude_ai(d, len(_fotos(lista)), ig.captions_anteriores(carpeta_fotos()))
        copiado = copiar_portapapeles(prompt)
        webbrowser.open("https://claude.ai/new")
        gr.Info("Prompt copiado. En claude.ai: adjunta las fotos, pega el prompt y copia la respuesta al "
                "cuadro «Texto»." if copiado else "claude.ai abierto, pero no se pudo copiar el prompt.")

    def abrir_instagram(cap, ya, fab, *sel):
        if not (cap or "").strip():
            raise gr.Error("Primero prepara la publicación.")
        copiado = copiar_portapapeles(cap)
        webbrowser.open(URL_INSTAGRAM)
        gr.Info("Texto copiado. En Instagram: Crear → Publicación, sube las fotos en orden y pega el texto."
                if copiado else "Instagram abierto. Copia el texto con el botón del cuadro de la publicación.")
        return registrar(cap, ya, fab, *sel)

    def guardar(ficheros, cap, txt, alt_txt, pngs, preg, ya, ident, marcadas, nuevas, auto, pref, a_mano, *valores):
        rutas = _fotos(ficheros)
        if not rutas or not (cap or "").strip():
            raise gr.Error("Primero prepara la publicación.")
        d = _datos(*valores, menciones=menciones_elegidas(marcadas, nuevas))
        pub = ig.Publicacion(hook=(txt or "").strip().split("\n", 1)[0], caption=cap, alt_text=alt_txt or "",
                             hashtags=hashtags_elegidos(auto, pref, a_mano),
                             musica=ig.musica(d.epoca), formato=ig.formato_publicacion(len(rutas)),
                             titulos_historia=[], pregunta=preg or "", origen="editado", texto=txt or "")
        from PIL import Image
        pantallas = [Image.open(_ruta(p[0] if isinstance(p, (list, tuple)) else p)) for p in (pngs or [])]
        ident = ident or uuid.uuid4().hex                 # sin «Preparar» (texto de claude.ai): se fija aquí
        carpeta = ig.exportar(carpeta_fotos(), d, pub, rutas, pantallas, ident=ident)
        try:
            mostrar = f"~/{carpeta.relative_to(Path.home())}"
        except ValueError:
            mostrar = str(carpeta)
        ya = registrar(cap, ya, d.fabricante, marcadas, nuevas, auto, pref, a_mano)
        return f"Guardado en `{mostrar}` (fotos numeradas, historia y publicacion.txt).", ya, ident

    def guardar_registro(lista, cap, enlace, titulo_corto, pngs, *valores):
        d = _datos(*valores)
        rutas = _fotos(lista)
        n = len(rutas)
        formato = (f"Carrusel {n} fotos" if n > 1 else "Foto única" if n == 1 else "Publicación") + \
                  (" + historia" if pngs else "")
        titulo_ = (titulo_corto or "").strip() or d.ejercito or d.miniatura
        try:
            ig.anadir_al_registro(titulo_, d.nombre_juego, formato, enlace, cap or "")
        except ValueError as e:
            raise gr.Error(str(e))
        gr.Info("Guardado en el registro de publicaciones.")
        return ig.tabla_registro(), ""

    juego.change(lambda j: gr.update(visible=j == "otro"), juego, juego_otro, queue=False)

    epoca.change(filtrar_juegos, [epoca, todos_juegos, juego], juego, queue=False)
    todos_juegos.change(filtrar_juegos, [epoca, todos_juegos, juego], juego, queue=False)
    fabricante.change(marcar_del_fabricante, [fabricante, menciones_chk, menciones_fab],
                      [menciones_chk, menciones_fab], queue=False)
    carrusel = [fotos, elegida, vista, info_carrusel]
    subir.upload(al_subir, [fotos, subir], [*carrusel, subir])
    b_ultimas.click(traer_ultimas, fotos, carrusel)
    vista.select(elegir, fotos, [elegida, info_carrusel], queue=False)
    b_antes.click(lambda l, i: mover(l, i, -1), [fotos, elegida], carrusel, queue=False)
    b_despues.click(lambda l, i: mover(l, i, 1), [fotos, elegida], carrusel, queue=False)
    b_quitar.click(quitar, [fotos, elegida], carrusel, queue=False)
    b_vaciar.click(lambda: ([], None, *vista_carrusel([])), None, carrusel, queue=False)
    # La historia sigue al carrusel: cada cambio de fotos o de orden rehace las pantallas.
    fotos.change(hacer_pantallas, [fotos, titulos, subtitulo, *campos], galeria, show_progress="hidden")
    texto.input(_info_hook, texto, info_hook, queue=False, show_progress="hidden")
    menciones_chk.change(guardar_nuevas, menciones_chk, menciones_chk, queue=False)
    for c in seleccion:
        if isinstance(c, gr.State):
            continue
        evento = c.input if isinstance(c, gr.Textbox) else c.change
        evento(componer, seleccion, [caption, info_tags], queue=False, show_progress="hidden")
    b_preparar.click(preparar, [fotos, usar_claude, menciones_chk, menciones_nuevas, *campos],
                     [aviso, formato, texto, info_hook, tags_auto, tags_pref, tags_mano, caption, info_tags, alt, musica,
                      titulos, subtitulo, galeria, instrucciones, pregunta, guardado, menciones_chk,
                      registrado, id_publicacion])
    b_prompt.click(copiar_prompt, [fotos, *campos], None)
    b_historias.click(hacer_pantallas, [fotos, titulos, subtitulo, *campos], galeria)
    datos_registro = [registrado, fabricante, menciones_chk, menciones_nuevas, tags_auto, tags_pref, tags_mano]
    b_instagram.click(abrir_instagram, [caption, *datos_registro], registrado, js=COPIAR_JS_VARIOS)
    b_guardar.click(guardar, [fotos, caption, texto, alt, galeria, pregunta, registrado, id_publicacion, menciones_chk,
                              menciones_nuevas, tags_auto, tags_pref, tags_mano, *campos],
                    [guardado, registrado, id_publicacion])
    ruta_claude.submit(cambiar_claude, ruta_claude, [ruta_claude, estado_claude], queue=False)
    ruta_claude.blur(cambiar_claude, ruta_claude, [ruta_claude, estado_claude], queue=False)
    b_registro.click(guardar_registro, [fotos, caption, enlace_post, titulo_post, galeria, *campos],
                     [tabla_registro, enlace_post])
    listas = [menciones_chk, fabricante, tags_pref, tags_mano, info_libreria, juego, tabla_registro]
    entradas_listas = [menciones_chk, tags_auto, tags_mano, epoca, todos_juegos, juego, fabricante]
    libreria.submit(cambiar_libreria, libreria, libreria).then(cargar_listas, entradas_listas, listas)
    libreria.blur(cambiar_libreria, libreria, libreria).then(cargar_listas, entradas_listas, listas)
    b_libreria.click(escoger_libreria, None, libreria).then(cargar_listas, entradas_listas, listas)
    b_recargar.click(cargar_listas, entradas_listas, listas)
    juego.input(mencion_del_juego, [juego, menciones_chk], menciones_chk, queue=False)
    return cargar_listas, listas, entradas_listas
