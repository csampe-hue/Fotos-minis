"""Interfaz web: python app.py  ->  abre http://127.0.0.1:7860"""

from __future__ import annotations

import hashlib
from dataclasses import replace
import os
import shutil
from datetime import datetime
import signal
import threading
import tempfile
import zipfile
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from fotos_minis.composicion import (PROPORCIONES, SUELOS, OpcionesEstudio, _pegar, calcular_lienzo, componer,
                                     mascara_suelo,
                                     descontaminar as limpiar_primer_plano)
from fotos_minis import perfiles, preferencias, publicar_ui
from fotos_minis.perfiles import CAMPOS_ESTUDIO, FABRICA
from fotos_minis.carrusel import borrar_partes, dividir, nombre_parte, partes_de_imagen
from fotos_minis.composicion import CARRUSEL_AUTO, partes_carrusel
from fotos_minis.individuales import (borrar_individuales, individuales as fotos_individuales, nombre_individual,
                                     superres_en_madre)
from fotos_minis.composicion import caja_sujeto
from fotos_minis.proceso import cargar, guardar, procesar
from fotos_minis.superres import ampliar_grupo
from fotos_minis.segmentacion import MODELO_POR_DEFECTO, MODELOS, mascara_bruta, refinar_mascara

_cache_mascaras: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _clave(arr: np.ndarray, modelo: str, huecos: int) -> str:
    return hashlib.sha1(arr.tobytes()).hexdigest() + f"|{modelo}|{huecos}"


def _mascara(arr: np.ndarray, modelo: str, huecos: int) -> tuple[np.ndarray, np.ndarray]:
    k = _clave(arr, modelo, huecos)
    if k not in _cache_mascaras:
        if len(_cache_mascaras) > 8:
            _cache_mascaras.clear()
        alfa = mascara_bruta(Image.fromarray(arr), modelo)
        alfa = refinar_mascara(arr, alfa, rellenar_huecos_px=int(huecos))
        # El primer plano limpio (lento) se calcula una vez por máscara: así mover los
        # controles de luz, horizonte o encuadre sólo recompone el fondo.
        _cache_mascaras[k] = (alfa, limpiar_primer_plano(arr, alfa))
    return _cache_mascaras[k]


def _opciones(*ajustes) -> OpcionesEstudio:
    """Ajustes de la interfaz (en el orden de CAMPOS_ESTUDIO) -> OpcionesEstudio."""
    return perfiles.a_opciones(dict(zip(CAMPOS_ESTUDIO, ajustes)))[0]


# Última combinación (foto + ajustes) procesada en cada pestaña del navegador.
_ultimas_firmas: dict[str, tuple] = {}


def _sesion(request: gr.Request | None) -> str:
    return getattr(request, "session_hash", None) or "local"


def carpeta_fotos() -> Path:
    """Carpeta de guardado elegida por el usuario (la última utilizada)."""
    return preferencias.carpeta_guardado()


# Nombre del resultado → foto original que lo generó (en esta sesión de la app), para
# avisar cuando otra foto con el mismo nombre (IMG_0001 de otro día) va a sustituirlo.
_origen_de_resultado: dict[str, str] = {}


def _avisar_si_otra_foto(ruta, nombre: str) -> None:
    nombre = str(carpeta_fotos() / nombre)      # sólo se sustituye dentro de la misma carpeta
    previa = _origen_de_resultado.get(nombre)
    origen = str(ruta)
    if previa is not None and previa != origen:
        gr.Warning(f"Ya había un «{Path(nombre).name}» de otra foto con el mismo nombre: se ha sustituido. "
                   "Si quieres conservar los dos, renombra una de las fotos originales.")
    _origen_de_resultado[nombre] = origen


def _guardar_copia(origen: Path, nombre: str) -> Path:
    """Copia el resultado a la carpeta «fotos». Con el mismo nombre se sobrescribe:
    al hacer varias pruebas con la misma foto original sólo queda la última."""
    destino = carpeta_fotos() / nombre
    tmp = destino.with_name(destino.name + ".tmp")
    shutil.copyfile(origen, tmp)
    tmp.replace(destino)  # sustitución atómica: nunca queda un fichero a medias
    return destino


def _aviso_guardado(ruta: Path) -> str:
    try:
        mostrar = ruta.relative_to(Path.home())
        mostrar = f"~/{mostrar}"
    except ValueError:
        mostrar = ruta
    return f"Guardado automáticamente en `{mostrar}`"


def cambiar_carpeta(texto):
    actual = carpeta_fotos()
    if texto and Path(str(texto).strip()).expanduser() == actual:
        return gr.skip()  # sin cambios (p. ej. al salir del campo tras pulsar Intro)
    try:
        carpeta = preferencias.fijar_carpeta_guardado(texto)
    except ValueError as e:
        gr.Warning(str(e))
        return str(carpeta_fotos())
    gr.Info(f"Las fotos se guardarán en {carpeta}")
    return str(carpeta)


def elegir_carpeta(actual):
    elegida = preferencias.elegir_carpeta_sistema(Path(actual) if actual else carpeta_fotos())
    if elegida is None:
        return gr.skip()
    return cambiar_carpeta(elegida)


def abrir_carpeta():
    carpeta = carpeta_fotos()
    if not preferencias.abrir_en_explorador(carpeta):
        gr.Info(f"Carpeta: {carpeta}")


def procesar_una(ruta, modelo, huecos, *ajustes, request: gr.Request = None, progress=gr.Progress()):
    sesion = _sesion(request)
    if ruta is None:
        # Al sustituir una foto por otra el componente pasa un instante por "vacío":
        # no se borra el resultado (sólo se borra al pulsar la X, ver limpiar()).
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    # Al aplicar un perfil cambian muchos controles a la vez y cada uno lanza un
    # evento: si los valores son los mismos que los del último resultado, no se repite.
    firma = (ruta, modelo, huecos, *ajustes)
    if firma == _ultimas_firmas.get(sesion):
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    img = cargar(ruta)
    arr = np.asarray(img)
    if _clave(arr, modelo, huecos) not in _cache_mascaras:
        progress(0.1, desc="Recortando la figura… (la primera foto tarda más: se cargan los modelos)")
    alfa, primer_plano = _mascara(arr, modelo, huecos)
    if (alfa > 0.5).mean() < 0.001:
        gr.Warning("No se detecta ninguna figura en esta foto: el resultado sale negro. "
                   "Prueba con otro modelo de recorte o con una foto con más contraste con el fondo.")
    progress(0.9, desc="Componiendo el fondo…")
    op = _opciones(*ajustes)
    suelo_m = None
    if op.suelo == "original":
        suelo_m = mascara_suelo(arr, alfa, op)
        if suelo_m is None:
            gr.Warning("No se distingue el suelo de la pared en esta foto: se usa el suelo de estudio.")
    if op.nitidez > 0:
        progress(0.92, desc="Corrigiendo el desenfoque por distancia…")
    out = componer(arr, alfa, op, primer_plano, suelo_mascara=suelo_m)
    # "Antes" con el mismo encuadre que el resultado, para que el comparador coincida.
    ox, oy, W, H = calcular_lienzo(alfa, op, dentro_de_la_foto=suelo_m is not None)
    antes = np.zeros((H, W, 3), np.uint8)
    _pegar(antes, arr, ox, oy)
    # Foto de grupo («madre»): super-resolución opcional (pedida para ella, o porque
    # sólo hay una figura y se han marcado las individuales). Las individuales se
    # sacan de ``out`` sin ampliar (ellas se amplían por su cuenta).
    grupo = out
    texto_sr = ""
    madre_ampliada = superres_en_madre(op, alfa, arr)
    if madre_ampliada:
        progress(0.95, desc="Super-resolución de la foto de grupo…")
        grupo, aviso_sr = ampliar_grupo(out, op.superres, partes_carrusel(alfa, op))
        if aviso_sr:
            gr.Warning(aviso_sr)
        if grupo.shape != out.shape:
            # El comparador enseña lo que aporta la IA: el mismo resultado sin
            # super-resolución (ampliado de forma normal, bicúbica) frente a con ella.
            # Comparado con la foto original sólo se vería el cambio de fondo.
            antes = np.asarray(Image.fromarray(out).resize(grupo.shape[1::-1], Image.BICUBIC))
            texto_sr = (f"Super-resolución ×{grupo.shape[0] / out.shape[0]:.2g} aplicada a la foto madre "
                        f"({out.shape[1]}×{out.shape[0]} → {grupo.shape[1]}×{grupo.shape[0]} px). "
                        "En «Antes / después» se compara sin y con super-resolución: amplía con la lupa "
                        "para ver la diferencia.")
    base = Path(ruta).stem
    temporal = Path(tempfile.mkdtemp())
    destino = temporal / f"{base}_estudio.png"
    resultado = Image.fromarray(grupo)
    resultado.info.update(img.info)
    guardar(resultado, destino)
    _avisar_si_otra_foto(ruta, destino.name)
    guardado = _guardar_copia(destino, destino.name)
    aviso = _aviso_guardado(guardado)
    descarga = destino

    # Carrusel: además de la imagen completa (sin cortar) se guardan las N partes
    # cuadradas. Las partes de pruebas anteriores de esta foto se eliminan siempre.
    borrar_partes(carpeta_fotos(), base)
    galeria = None
    n = partes_carrusel(alfa, op)
    if n:
        a_l = np.zeros((H, W), np.float32)
        _pegar(a_l, alfa, ox, oy)
        x0, y0, x1, y1 = caja_sujeto(a_l, umbral=0.5)
        if (alfa > 0.5).sum() > (a_l > 0.5).sum() * 1.01:
            gr.Warning("La foto no es lo bastante ancha para este carrusel sin salirse de ella: "
                       "parte de las figuras queda fuera. Prueba con menos partes o con suelo de estudio.")
        galeria = []
        descarga = temporal / f"{base}_carrusel.zip"
        with zipfile.ZipFile(descarga, "w") as z:
            z.write(destino, destino.name)
            for i, parte in enumerate(dividir(resultado, n), 1):
                nombre = nombre_parte(base, i, n)
                guardar(parte, temporal / nombre)
                _guardar_copia(temporal / nombre, nombre)
                z.write(temporal / nombre, nombre)
                galeria.append((str(temporal / nombre), f"{i} de {n}"))
        aviso += f" y las {n} partes del carrusel (`{nombre_parte(base, 1, n)}`…)"
        if op.carrusel == CARRUSEL_AUTO:
            aviso += f". Automático: **{n} partes** es lo que mejor aprovecha esta foto."
        else:
            mejor = partes_carrusel(alfa, replace(op, carrusel=CARRUSEL_AUTO))
            if mejor != n:
                aviso += (f". Para esta foto, con **{mejor} partes** las minis ocuparían más espacio "
                          "(o elige «Auto»).")

    # Fotos individuales: una por figura (si hay varias), centrada y entera; recortada
    # de la foto de grupo o, si no cabe o asoman otras figuras, con fondo nuevo.
    borrar_individuales(carpeta_fotos(), base)
    individuales = None
    if op.individuales:
        avisos_sr: list[str] = []
        lista, tapadas = fotos_individuales(out, alfa, op, arr, primer_plano, avisos=avisos_sr)
        for msg in avisos_sr:
            gr.Warning(msg)
        trozos = [im for im, _ in lista]
        if trozos:
            individuales = []
            if descarga == destino:                       # aún no hay ZIP (sin carrusel)
                descarga = temporal / f"{base}_fotos.zip"
                with zipfile.ZipFile(descarga, "w") as z:
                    z.write(destino, destino.name)
            with zipfile.ZipFile(descarga, "a") as z:
                for i, trozo in enumerate(trozos, 1):
                    nombre = nombre_individual(base, i)
                    im = Image.fromarray(trozo)
                    im.info.update(img.info)
                    guardar(im, temporal / nombre)
                    _guardar_copia(temporal / nombre, nombre)
                    z.write(temporal / nombre, nombre)
                    individuales.append((str(temporal / nombre), f"Figura {i} · {lista[i - 1][1]}"))
            aviso += ("" if aviso.endswith(".") else ".") + f" Además, {len(trozos)} fotos individuales (`{nombre_individual(base, 1)}`…)"
            if tapadas:
                aviso += (f"; {tapadas} figura{'s' if tapadas > 1 else ''} casi oculta{'s' if tapadas > 1 else ''} "
                          "tras otras no se puede{} mostrar entera{} y se omite{}.").format(
                              *(("n", "s", "n") if tapadas > 1 else ("", "", "")))
        else:
            aviso += ("" if aviso.endswith(".") else ".") + " Sólo se detecta una figura: no se generan fotos individuales"
            aviso += (" y la super-resolución se aplica a la foto madre." if madre_ampliada and grupo is not out
                      else ".")

    if texto_sr:
        aviso += ("" if aviso.endswith(".") else ".") + " " + texto_sr
    mascara = Image.fromarray(np.round(alfa * 255).astype(np.uint8))
    _ultimas_firmas[sesion] = firma
    return ((Image.fromarray(antes), resultado), mascara, str(descarga), aviso, galeria,
            individuales)


def procesar_desde_ui(request: gr.Request, progress=gr.Progress(), *entradas):
    """Punto de entrada de la interfaz. Gradio sólo inyecta la sesión y la barra de
    progreso en parámetros posicionales anteriores a *args, por eso van primero."""
    return procesar_una(*entradas, request=request, progress=progress)


# --------------------------------------------------------------------------- #
# Perfiles
# --------------------------------------------------------------------------- #

def _opciones_perfil(seleccion: str | None = None):
    return gr.update(choices=[FABRICA, *perfiles.listar()], value=seleccion)


def _estado_perfiles(mensaje: str = "") -> str:
    texto = f"Al abrir se aplica: **{perfiles.predeterminado()}**"
    return f"{mensaje}\n\n{texto}" if mensaje else texto


def _valores_controles(valores: dict) -> list:
    return [valores[k] for k in perfiles.CAMPOS]


def al_abrir():
    """Al cargar la página se aplican los ajustes del perfil predeterminado."""
    nombre = perfiles.predeterminado()
    return [*_valores_controles(perfiles.obtener(nombre)), _opciones_perfil(nombre),
            _estado_perfiles(), preferencias.apariencia(), str(carpeta_fotos())]


def guardar_apariencia(modo):
    preferencias.fijar_apariencia(modo)


def aplicar_perfil(nombre):
    try:
        valores = perfiles.obtener(nombre)
    except KeyError as e:
        raise gr.Error(str(e))
    return [*_valores_controles(valores), _estado_perfiles(f"Aplicado «{nombre or FABRICA}».")]


def guardar_perfil(nombre, al_abrir_tambien, *controles):
    try:
        nombre = perfiles.guardar(nombre, dict(zip(perfiles.CAMPOS, controles)), al_abrir_tambien)
    except ValueError as e:
        raise gr.Error(str(e))
    return _opciones_perfil(nombre), "", _estado_perfiles(f"Guardado «{nombre}».")


def usar_al_abrir(nombre):
    perfiles.fijar_predeterminado(nombre)
    return _estado_perfiles(f"«{nombre or FABRICA}» se aplicará al abrir la aplicación.")


def borrar_perfil(nombre):
    if not nombre or nombre == FABRICA:
        raise gr.Error("Los valores de fábrica no se pueden borrar.")
    perfiles.borrar(nombre)
    return _opciones_perfil(FABRICA), _estado_perfiles(f"Borrado «{nombre}».")


def _grupo_ampliado(r, op: OpcionesEstudio, nombre: str, imagen: np.ndarray | None = None) -> Image.Image:
    """La foto de grupo del lote, con super-resolución si se ha pedido para ella (o si
    tiene una sola figura y se han marcado las individuales)."""
    alfa = np.asarray(r.mascara, np.float32) / 255.0
    if not superres_en_madre(op, alfa, imagen):
        return r.estudio
    arr, aviso = ampliar_grupo(np.asarray(r.estudio), op.superres, partes_carrusel(alfa, op))
    if aviso:
        gr.Warning(f"{nombre}: {aviso}")
    im = Image.fromarray(arr)
    im.info.update(r.estudio.info)
    return im


def _una_del_lote(f, op: OpcionesEstudio, modelo, huecos, carpeta: Path, base: str | None = None) -> list[str]:
    """Procesa una foto del lote y devuelve los nombres de los ficheros que ha creado en ``carpeta``.
    ``base`` es el nombre de salida (por defecto, el de la foto sin extensión)."""
    nombres = []
    base = base or Path(f).stem
    r = procesar(f, op, modelo=modelo, rellenar_huecos_px=int(huecos))
    original = np.asarray(cargar(f))
    estudio = _grupo_ampliado(r, op, Path(f).name, original)
    nombre = f"{base}_estudio.png"
    guardar(estudio, carpeta / nombre)
    nombres.append(nombre)
    n = partes_de_imagen(estudio) if op.carrusel else 0
    if n:
        for i, parte in enumerate(dividir(estudio, n), 1):
            nombre = nombre_parte(base, i, n)
            guardar(parte, carpeta / nombre)
            nombres.append(nombre)
    if op.individuales:
        alfa_f = np.asarray(r.mascara, np.float32) / 255.0
        avisos_sr: list[str] = []
        lista, _ = fotos_individuales(np.asarray(r.estudio), alfa_f, op, original, avisos=avisos_sr)
        for msg in avisos_sr:
            gr.Warning(f"{Path(f).name}: {msg}")
        for i, (trozo, _) in enumerate(lista, 1):
            nombre = nombre_individual(base, i)
            guardar(Image.fromarray(trozo), carpeta / nombre)
            nombres.append(nombre)
    return nombres


def procesar_lote(ficheros, modelo, huecos, *ajustes, progress=gr.Progress()):
    """Procesa varias fotos. Una foto que falla (dañada, formato no soportado…) no detiene
    el lote: se avisa y se sigue con las demás."""
    if not ficheros:
        return None, ""
    op = _opciones(*ajustes)
    carpeta = Path(tempfile.mkdtemp())
    zip_path = carpeta / "fotos_estudio.zip"
    fallidas: list[str] = []
    usados: set[str] = set()
    with zipfile.ZipFile(zip_path, "w") as z:
        for f in progress.tqdm(ficheros, desc="Procesando"):
            ruta = f if isinstance(f, str) else getattr(f, "name", str(f))
            # Dos fotos con el mismo nombre (IMG_0001 de días distintos): la segunda lleva «_2».
            base, k = Path(ruta).stem, 1
            while base.lower() in usados:
                k += 1
                base = f"{Path(ruta).stem}_{k}"
            try:
                nombres = _una_del_lote(ruta, op, modelo, huecos, carpeta, base)
            except Exception as e:  # noqa: BLE001 - una foto mala no debe tirar el lote entero
                fallidas.append(Path(ruta).name)
                gr.Warning(f"{Path(ruta).name}: no se ha podido procesar ({type(e).__name__}). Se sigue con las demás.")
                continue
            usados.add(base.lower())
            for nombre in nombres:
                z.write(carpeta / nombre, nombre)
    if len(fallidas) == len(ficheros):
        raise gr.Error("No se ha podido procesar ninguna foto: " + ", ".join(fallidas))
    guardado = _guardar_copia(zip_path, f"fotos_estudio_{datetime.now():%Y-%m-%d_%H-%M-%S}.zip")
    aviso = _aviso_guardado(guardado)
    if fallidas:
        aviso += f". ⚠️ Sin procesar ({len(fallidas)}): {', '.join(fallidas)}"
    return str(zip_path), aviso


def limpiar(request: gr.Request = None):
    """La X de la foto original: se vacía también el resultado."""
    _ultimas_firmas.pop(_sesion(request), None)
    return None, None, None, "", None, None


# En la aplicación de escritorio (escritorio.py) cerrar consiste en cerrar su ventana.
AL_CERRAR = None


def cerrar_aplicacion():
    """Detiene el servidor de forma ordenada: equivale a pulsar Ctrl + C en la terminal
    (Gradio cierra el servidor y el programa termina). Se hace con un pequeño retraso
    para que el navegador reciba antes la respuesta."""
    if AL_CERRAR is not None:
        threading.Timer(0.8, AL_CERRAR).start()
    else:
        threading.Timer(0.8, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    return gr.update(value="Cerrando…", interactive=False)


AVISO_CIERRE = """() => {
    setTimeout(() => {
        document.body.innerHTML = '<div style="font-family:sans-serif;max-width:32rem;margin:20vh auto;'
            + 'text-align:center;color:#333"><h2>Fotos Minis se ha cerrado</h2>'
            + '<p>Ya puedes cerrar esta pestaña. Para volver a usarla, abre de nuevo el lanzador.</p></div>';
    }, 1500);
}"""


# Aplica la apariencia en el navegador. Gradio usa la clase "dark" en <body>. En
# modo "sistema" sigue además los cambios del sistema operativo en caliente.
APLICAR_APARIENCIA = """(modo) => {
    const medio = window.matchMedia('(prefers-color-scheme: dark)');
    window.__fmModo = modo;
    const aplicar = () => {
        const m = window.__fmModo;
        document.body.classList.toggle('dark', m === 'nocturno' || (m === 'sistema' && medio.matches));
    };
    if (!window.__fmEscucha) { medio.addEventListener('change', aplicar); window.__fmEscucha = true; }
    aplicar();
    return modo;
}"""

CSS = """
.gradio-container { max-width: 100% !important; padding: 10px 20px 16px !important; }
#cabecera { align-items: center; gap: 12px; }
#cabecera h1 { margin: 0 0 2px; font-size: 1.45rem; }
#cabecera p { margin: 0; opacity: .75; }
#boton-cerrar, #boton-inicio { align-self: center; }
#fila-carrusel { align-items: stretch; }
/* Un Markdown vacío (avisos, estados…) ocupa 0 px pero suma el hueco de la columna:
   desplazaba hacia abajo la caja siguiente y desalineaba las columnas. Mientras no tenga
   texto no se dibuja; en cuanto lo tiene, vuelve a aparecer. */
.block.hide-container:has(> [data-testid="markdown-wrapper"] span.md:empty) { display: none !important; }
/* Vista previa del carrusel: una fila de miniaturas con el alto de la caja (sin scroll
   vertical); si no caben a lo ancho, se desplaza en horizontal. */
#vista-carrusel .grid-wrap { overflow-x: auto !important; overflow-y: hidden !important; }
#vista-carrusel .grid-container { display: flex !important; flex-wrap: nowrap !important; gap: 8px;
  height: 100% !important; box-sizing: border-box; align-items: stretch; }
#vista-carrusel .gallery-item { height: 100% !important; width: auto !important; min-width: 0 !important;
  max-width: none !important; flex: 0 0 auto !important; }
#vista-carrusel .thumbnail-item { height: 100% !important; width: auto !important; aspect-ratio: auto !important; }
#vista-carrusel .thumbnail-item img { height: 100% !important; width: auto !important; max-width: none !important;
  object-fit: contain !important; }
#info-carrusel { flex: 3 1 260px !important; }
#info-carrusel p { margin: 6px 0 0; font-size: 13px; }
#inicio { max-width: 980px; margin: 6vh auto 0; }
#inicio h2 { text-align: center; }
.opcion-inicio { min-height: 220px !important; font-size: 1.25rem !important; white-space: pre-line !important;
                 line-height: 1.35 !important; border-radius: 14px !important; }
/* Panel de ajustes: ocupa la altura de la ventana y se desplaza por su cuenta. */
#panel { position: sticky; top: 8px; max-height: calc(100vh - 150px); overflow-y: auto;
         overflow-x: hidden; padding-right: 4px; flex-wrap: nowrap !important; }
#panel > * { flex-shrink: 0; }
/* Con una foto cargada Gradio oculta su zona de soltar y, al arrastrar otra encima,
   algunos navegadores (Safari) la vacían sin recoger la nueva. La zona de soltar se
   mantiene activa como una capa invisible sobre la foto: soltar otra la sustituye por
   el mismo camino que la primera vez, y un clic abre el selector de ficheros. */
#entrada .upload-container { position: relative; }
#entrada button.upload-container.hidden {
  display: flex !important; position: absolute !important; inset: 0 !important;
  width: 100% !important; height: 100% !important; opacity: 0 !important; z-index: 5;
}
#entrada .top-panel { z-index: 10; }
/* Pestañas del panel compactas, para que quepan las cinco sin menú "⋯". */
#panel .tab-wrapper button { padding: 6px 8px !important; font-size: 13px !important; }
#fila-carpeta { align-items: flex-end; gap: 8px; }
#fila-carpeta > button { height: 38px; margin-bottom: 2px; }
#guardado p { margin: 4px 0 0; font-size: 13px; opacity: .8; text-align: center; }
#apariencia { width: 330px !important; min-width: 330px !important; flex: none !important; }
#apariencia .wrap { flex-wrap: nowrap; gap: 6px; }
#apariencia label { padding: 6px 10px !important; white-space: nowrap; }
#visor-tabs .tabitem { padding: 0 !important; }
#comparador, #mascara, #galeria, #galeria-ind { height: calc(100vh - 405px) !important; min-height: 360px; }
/* Las imágenes ocupan todo el alto disponible del visor, sin deformarse. */
#comparador .content, #comparador .content img,
#mascara .image-container, #mascara img { height: 100% !important; max-height: none !important; }
#comparador img, #mascara img { width: 100% !important; object-fit: contain; }
/* Pantalla completa: Gradio fija el bloque sobre toda la ventana, pero la altura del
   visor de arriba seguía mandando y sólo se cubría la parte superior. */
#comparador.fullscreen, #mascara.fullscreen, #galeria.fullscreen, #galeria-ind.fullscreen {
  inset: 0 !important; width: 100vw !important; height: 100vh !important; max-height: none !important;
}
.fullscreen .slider-wrap, .fullscreen .slider-wrap > .wrap { height: 100% !important; max-height: none !important; }
.fullscreen img { max-height: none !important; }
#mascara.fullscreen .image-container, #mascara.fullscreen .image-container > button,
#mascara.fullscreen .image-frame { height: 100% !important; width: 100% !important; }
#mascara.fullscreen .image-frame img { width: 100% !important; height: 100% !important; object-fit: contain; }
#galeria.fullscreen .preview, #galeria-ind.fullscreen .preview { height: 100% !important; }
#galeria.fullscreen .media-button img, #galeria-ind.fullscreen .media-button img {
  width: 100% !important; height: 100% !important; object-fit: contain; }
/* Zoom con la rueda y ventana completa en cualquier imagen (ver ZOOM_IMAGENES): la imagen
   ampliada no se sale de su hueco. */
.image-frame, .media-button, .grid-container .thumbnail-item { overflow: hidden !important; }
img.fm-zoom { transform-origin: 0 0; will-change: transform; }
img.fm-zoom.fm-ampliada { cursor: grab; }
img.fm-zoom.fm-arrastrando { cursor: grabbing; }
#fm-boton { display: none; position: fixed; z-index: 1000; padding: 3px 9px; font-size: 12px; line-height: 1.4;
  border-radius: 7px; border: 1px solid rgba(255,255,255,.35); background: rgba(20,20,20,.72); color: #fff;
  cursor: pointer; backdrop-filter: blur(3px); }
#fm-boton:hover { background: rgba(20,20,20,.92); }
#fm-visor { display: none; position: fixed; inset: 0; z-index: 1001; background: rgba(0,0,0,.94); }
#fm-visor.fm-abierto { display: block; }
#fm-visor .fm-marco { position: absolute; inset: 0; overflow: hidden; }
#fm-visor .fm-marco img { width: 100%; height: 100%; object-fit: contain; display: block; user-select: none; }
#fm-visor button { position: absolute; z-index: 2; border: 1px solid rgba(255,255,255,.3); color: #fff;
  background: rgba(40,40,40,.7); border-radius: 50%; width: 44px; height: 44px; font-size: 18px; cursor: pointer; }
#fm-visor button:hover { background: rgba(70,70,70,.9); }
#fm-visor .fm-cerrar { top: 14px; right: 14px; }
#fm-visor .fm-ant { left: 14px; top: calc(50% - 22px); }
#fm-visor .fm-sig { right: 14px; top: calc(50% - 22px); }
#fm-visor .fm-cuenta { position: absolute; bottom: 12px; left: 0; right: 0; text-align: center; color: #ddd;
  font-size: 13px; pointer-events: none; }
@media (max-width: 960px) {
  #cabecera { flex-wrap: wrap !important; }
  #titulo { flex: 1 1 100% !important; min-width: 100% !important; }
  #panel { position: static; max-height: none; overflow: visible; }
  #comparador, #mascara, #galeria, #galeria-ind { height: 70vh !important; }
}
"""

# Zoom y ventana completa en todas las vistas previas (procesado de fondo e Instagram):
# - La rueda del ratón amplía cualquier imagen (máscara, carrusel, individuales, foto
#   original, miniaturas del carrusel de Instagram, pantallas de la historia, fotos en
#   pantalla completa…) hacia el punto del cursor y, ampliada, se arrastra para moverla.
#   Con la imagen sin ampliar, la rueda hacia abajo y el desplazamiento horizontal siguen
#   moviendo la página o la fila de miniaturas. Un clic sin arrastrar hace lo de siempre
#   (abrir la foto, elegirla en el carrusel…).
# - Al pasar el ratón por una imagen aparece «⛶ Ventana completa»: la abre sobre toda la
#   ventana, también con zoom; con varias (galerías) se pasa de una a otra con ◀ ▶ o las
#   flechas del teclado, y se cierra con Esc, ✕ o un clic fuera de la foto. (El comparador
#   antes/después ya trae su propio zoom y su botón de pantalla completa de Gradio.)
ZOOM_IMAGENES = """
<script>
(() => {
  if (window.__fmZoom) return;
  window.__fmZoom = true;
  // Imágenes que se amplían con la rueda (no las tiras pequeñas bajo la foto abierta).
  const SEL = '.image-frame img, .media-button img, .grid-container .thumbnail-item img, #fm-visor img';
  // Imágenes con botón «Ventana completa».
  const SEL_VENTANA = '.image-frame img, .media-button img, .grid-container .thumbnail-item img';
  const MAX = 15, UMBRAL = 4;
  const estado = new WeakMap();
  const de = (img) => estado.get(img) || {s: 1, x: 0, y: 0};
  // La imagen bajo el cursor, aunque haya algo transparente encima (la zona invisible
  // para soltar otra foto sobre la original).
  function bajo(ev, sel) {
    const t = ev.target;
    if (t && t.closest && t.closest('#fm-boton')) return null;
    const directa = t && t.closest && t.closest(sel);
    if (directa) return directa;
    for (const el of document.elementsFromPoint(ev.clientX, ev.clientY)) {
      if (el.id === 'fm-visor') break;
      if (el.matches && el.matches(sel)) return el;
    }
    return null;
  }
  function aplicar(img, e) {
    // Sin salirse: la imagen ampliada siempre cubre el hueco que ocupaba.
    const w = img.offsetWidth, h = img.offsetHeight;
    if (e.s <= 1) { e.s = 1; e.x = 0; e.y = 0; }
    e.x = Math.min(0, Math.max(w * (1 - e.s), e.x));
    e.y = Math.min(0, Math.max(h * (1 - e.s), e.y));
    estado.set(img, e);
    img.classList.add('fm-zoom');
    img.classList.toggle('fm-ampliada', e.s > 1);
    img.style.transform = e.s > 1 ? `translate(${e.x}px, ${e.y}px) scale(${e.s})` : '';
  }
  function reiniciar(img) { estado.delete(img); img.style.transform = ''; img.classList.remove('fm-ampliada'); }
  // Posición del cursor respecto a la esquina de la imagen sin transformar.
  function local(img, ev) {
    const r = img.getBoundingClientRect(), e = de(img);
    return [ev.clientX - (r.left - e.x), ev.clientY - (r.top - e.y)];
  }
  document.addEventListener('wheel', (ev) => {
    // Con la ventana completa abierta, la página de detrás no se mueve.
    if (visor.classList.contains('fm-abierto')) ev.preventDefault();
    const img = bajo(ev, SEL);
    if (!img) return;
    const e = de(img);
    // Sin ampliar, el desplazamiento horizontal (fila de miniaturas) y la rueda hacia abajo
    // (bajar por la página) siguen funcionando como siempre.
    if (Math.abs(ev.deltaX) > Math.abs(ev.deltaY) || ev.shiftKey) return;
    if (e.s <= 1 && ev.deltaY > 0) return;
    ev.preventDefault();
    const [px, py] = local(img, ev);
    const s = Math.min(MAX, Math.max(1, e.s * Math.exp(-ev.deltaY * 0.0015)));
    e.x = px - (px - e.x) * s / e.s;
    e.y = py - (py - e.y) * s / e.s;
    e.s = s;
    aplicar(img, e);
    colocarBoton(null);
  }, {passive: false, capture: true});
  let arrastre = null, anularClic = false;
  document.addEventListener('pointerdown', (ev) => {
    const img = ev.button === 0 && bajo(ev, SEL);
    anularClic = false;
    if (!img || de(img).s <= 1) return;
    const e = de(img);
    arrastre = {img, x0: ev.clientX, y0: ev.clientY, ex: e.x, ey: e.y, movido: false};
  }, true);
  document.addEventListener('pointermove', (ev) => {
    if (!arrastre) return;
    const dx = ev.clientX - arrastre.x0, dy = ev.clientY - arrastre.y0;
    if (!arrastre.movido && Math.hypot(dx, dy) < UMBRAL) return;
    arrastre.movido = true;
    arrastre.img.classList.add('fm-arrastrando');
    ev.preventDefault();
    const e = de(arrastre.img);
    e.x = arrastre.ex + dx; e.y = arrastre.ey + dy;
    aplicar(arrastre.img, e);
  }, true);
  document.addEventListener('pointerup', () => {
    if (!arrastre) return;
    anularClic = arrastre.movido;
    arrastre.img.classList.remove('fm-arrastrando');
    arrastre = null;
  }, true);
  // Tras arrastrar, el clic que genera el navegador no debe abrir ni elegir otra foto
  // (ni abrir el selector de ficheros sobre la foto original).
  document.addEventListener('click', (ev) => {
    if (anularClic) { anularClic = false; ev.stopPropagation(); ev.preventDefault(); }
  }, true);
  document.addEventListener('dragstart', (ev) => {
    if (ev.target.closest && ev.target.closest(SEL)) ev.preventDefault();
  }, true);

  // ---------- Ventana completa ----------
  const boton = document.createElement('button');
  boton.id = 'fm-boton'; boton.type = 'button'; boton.textContent = '⛶ Ventana completa';
  boton.title = 'Ver en ventana completa (con zoom)';
  let imgBoton = null;
  function colocarBoton(img) {
    imgBoton = img;
    if (!img || visor.classList.contains('fm-abierto') || img.closest('.block.fullscreen')) {
      boton.style.display = 'none'; return;
    }
    // Esquina inferior izquierda del hueco visible de la imagen (arriba están los iconos de Gradio).
    const caja = (img.closest('.thumbnail-item, .image-frame, .media-button') || img).getBoundingClientRect();
    const r = img.getBoundingClientRect();
    const izq = Math.max(caja.left, r.left), abajo = Math.min(caja.bottom, r.bottom);
    if (caja.width < 70 || caja.height < 40) { boton.style.display = 'none'; return; }
    boton.style.display = 'block';
    boton.style.left = (izq + 6) + 'px';
    boton.style.top = (abajo - boton.offsetHeight - 6) + 'px';
  }
  let pendiente = null;
  document.addEventListener('pointermove', (ev) => {
    if (arrastre) return;
    if (ev.target === boton) return;
    if (pendiente) return;
    pendiente = requestAnimationFrame(() => {
      pendiente = null;
      colocarBoton(bajo(ev, SEL_VENTANA));
    });
  }, true);
  document.addEventListener('scroll', () => colocarBoton(null), true);

  const visor = document.createElement('div');
  visor.id = 'fm-visor';
  visor.innerHTML = '<div class="fm-marco"><img alt=""></div>'
    + '<button type="button" class="fm-cerrar" title="Cerrar (Esc)">✕</button>'
    + '<button type="button" class="fm-ant" title="Anterior (←)">◀</button>'
    + '<button type="button" class="fm-sig" title="Siguiente (→)">▶</button>'
    + '<div class="fm-cuenta"></div>';
  const imgVisor = visor.querySelector('img');
  let lista = [], pos = 0;
  function mostrar(i) {
    pos = (i + lista.length) % lista.length;
    reiniciar(imgVisor);
    imgVisor.src = lista[pos];
    const varias = lista.length > 1;
    visor.querySelector('.fm-ant').style.display = varias ? '' : 'none';
    visor.querySelector('.fm-sig').style.display = varias ? '' : 'none';
    visor.querySelector('.fm-cuenta').textContent = varias ? `${pos + 1} / ${lista.length}` : '';
  }
  function abrir(img) {
    // En una galería, todas sus fotos (en orden); si no, sólo ésa.
    const bloque = img.closest('.block');
    const grupo = img.closest('.grid-container, .preview') && bloque
      ? [...bloque.querySelectorAll('.grid-container .thumbnail-item img')] : [];
    lista = grupo.length ? grupo.map((x) => x.currentSrc || x.src) : [img.currentSrc || img.src];
    const i = lista.indexOf(img.currentSrc || img.src);
    visor.classList.add('fm-abierto');
    colocarBoton(null);
    mostrar(i < 0 ? 0 : i);
  }
  function cerrar() { visor.classList.remove('fm-abierto'); reiniciar(imgVisor); imgVisor.removeAttribute('src'); }
  boton.addEventListener('click', (ev) => {
    ev.stopPropagation(); ev.preventDefault();
    if (imgBoton) abrir(imgBoton);
  });
  visor.addEventListener('click', (ev) => {
    if (ev.target.closest('.fm-ant')) mostrar(pos - 1);
    else if (ev.target.closest('.fm-sig')) mostrar(pos + 1);
    else if (ev.target.closest('.fm-cerrar') || ev.target === visor || ev.target.classList.contains('fm-marco')) cerrar();
  });
  document.addEventListener('keydown', (ev) => {
    if (!visor.classList.contains('fm-abierto')) return;
    if (ev.key === 'Escape') cerrar();
    else if (ev.key === 'ArrowLeft' && lista.length > 1) mostrar(pos - 1);
    else if (ev.key === 'ArrowRight' && lista.length > 1) mostrar(pos + 1);
    else return;
    ev.preventDefault(); ev.stopPropagation();
  }, true);
  const montar = () => { document.body.appendChild(visor); document.body.appendChild(boton); };
  if (document.body) montar(); else document.addEventListener('DOMContentLoaded', montar);

  // Una foto nueva (otra de la galería) y entrar o salir de pantalla completa empiezan sin zoom.
  document.addEventListener('load', (ev) => {
    if (ev.target.tagName === 'IMG' && ev.target.classList.contains('fm-zoom')) reiniciar(ev.target);
  }, true);
  new MutationObserver((cambios) => {
    for (const c of cambios) {
      if (c.attributeName === 'src' && c.target.classList.contains('fm-zoom')) reiniciar(c.target);
      if (c.attributeName === 'class' && c.target.classList.contains('block')
          && c.oldValue && c.oldValue.includes('fullscreen') !== c.target.classList.contains('fullscreen'))
        c.target.querySelectorAll('img.fm-zoom').forEach(reiniciar);
    }
  }).observe(document.documentElement, {subtree: true, attributes: true,
                                         attributeFilter: ['src', 'class'], attributeOldValue: true});
})();
</script>
"""

TITULOS = {
    "inicio": "# Fotos Minis\nProcesa las fotos de tus miniaturas o prepara su publicación en Instagram.",
    "procesar": "# Fotos Minis · Fondo negro de estudio\n"
                "Sustituye el fondo por un negro de estudio conservando intactos la figura y la peana.",
    "publicar": "# Fotos Minis · Publicar en Instagram\n"
                "Publicaciones e historias para @sampepainting a partir de las fotos de tus miniaturas.",
}


def ir_a(pantalla: str):
    """Muestra una de las tres pantallas (inicio, procesar, publicar)."""
    return (gr.update(visible=pantalla == "inicio"), gr.update(visible=pantalla == "procesar"),
            gr.update(visible=pantalla == "publicar"), gr.update(value=TITULOS[pantalla]),
            gr.update(visible=pantalla != "inicio"))


with gr.Blocks(title="Fotos Minis", fill_width=True) as demo:
    with gr.Row(elem_id="cabecera", equal_height=True):
        titulo = gr.Markdown(TITULOS["inicio"], elem_id="titulo")
        boton_inicio = gr.Button("← Inicio", scale=0, min_width=110, visible=False, elem_id="boton-inicio")
        apariencia = gr.Radio([(v, k) for k, v in preferencias.APARIENCIAS.items()],
                              value="sistema", label="Apariencia", scale=0, min_width=320,
                              elem_id="apariencia", container=False)
        boton_cerrar = gr.Button("Cerrar aplicación", variant="stop", scale=0, min_width=180,
                                 elem_id="boton-cerrar")

    # ---------------- Pantalla de inicio: elegir qué hacer ----------------
    with gr.Column(visible=True, elem_id="inicio") as pantalla_inicio:
        gr.Markdown("## ¿Qué quieres hacer?")
        with gr.Row(equal_height=True):
            b_ir_procesar = gr.Button("🖼️  Procesar imágenes\n\nFondo negro de estudio, carrusel e individuales",
                                      variant="primary", elem_classes="opcion-inicio")
            b_ir_publicar = gr.Button("📷  Publicar en Instagram\n\nTexto, hashtags, música e historias para @sampepainting",
                                      variant="secondary", elem_classes="opcion-inicio")

    with gr.Column(visible=False) as pantalla_procesar:
        with gr.Tabs():
            with gr.Tab("Una foto", id="una"):
                with gr.Row(equal_height=False):
                    # ---------------- Panel de ajustes ----------------
                    with gr.Column(scale=1, min_width=330, elem_id="panel"):
                        entrada = gr.Image(label="Foto original (suelta otra encima para cambiarla)", type="filepath", height=210, elem_id="entrada",
                                           sources=["upload", "clipboard"])
                        boton = gr.Button("Volver a procesar", variant="primary", size="sm")
                        # A la vista, fuera de las pestañas: dentro de «Recorte» no se encontraba.
                        nitidez = gr.Slider(0, 1, 0.0, step=0.05, label="🔍 Corregir desenfoque por distancia",
                                            elem_id="nitidez",
                                            info="Mide cuánto está desenfocada cada zona de la figura (profundidad "
                                                 "de campo) y la enfoca en esa medida. 0 = figura intacta")
                        with gr.Tabs():
                            with gr.Tab("Perfiles", id="perfiles"):
                                perfil = gr.Dropdown([FABRICA, *perfiles.listar()], value=FABRICA,
                                                     label="Perfil guardado", interactive=True)
                                with gr.Row():
                                    b_aplicar = gr.Button("Aplicar", variant="primary", size="sm", min_width=60)
                                    b_al_abrir = gr.Button("Usar al abrir", size="sm", min_width=60)
                                    b_borrar = gr.Button("Borrar", variant="stop", size="sm", min_width=60)
                                gr.Markdown("---")
                                nombre_perfil = gr.Textbox(label="Guardar los ajustes actuales como…",
                                                           placeholder="p. ej. Peanas de arena con horizonte")
                                con_al_abrir = gr.Checkbox(True, label="Usar este perfil al abrir la aplicación")
                                b_guardar = gr.Button("Guardar perfil", size="sm")
                                estado_perfiles = gr.Markdown()
                            with gr.Tab("Recorte", id="recorte"):
                                modelo = gr.Dropdown([(v, k) for k, v in MODELOS.items()],
                                                     value=MODELO_POR_DEFECTO, label="Modelo de segmentación")
                                huecos = gr.Slider(0, 5000, 0, step=50, label="Rellenar huecos de la máscara (px)",
                                                   info="Si aparecen agujeros en zonas oscuras de la figura")
                                descontaminar = gr.Checkbox(True, label="Limpiar el color del fondo antiguo en el contorno")
                            with gr.Tab("Luz", id="luz"):
                                halo = gr.Slider(0, 1, 0.10, step=0.01, label="Foco suave detrás de la figura")
                                vineteado = gr.Slider(0, 1, 0.35, step=0.01, label="Viñeteado")
                                sombra = gr.Slider(0, 1, 0.6, step=0.01, label="Sombra de contacto bajo la peana")
                                reflejo = gr.Slider(0, 1, 0.0, step=0.01, label="Reflejo en suelo negro brillante")
                                caida = gr.Slider(0.05, 0.6, 0.25, step=0.01, label="Longitud del reflejo")
                                oscurecer = gr.Slider(0, 0.6, 0.15, step=0.01, label="Integración del borde con el negro")
                                dominante = gr.Slider(0, 1, 0.0, step=0.01, label="Corregir dominante de color",
                                                      info="0 = colores originales intactos")
                                negro = gr.Slider(0, 40, 0, step=1, label="Nivel del negro de fondo")
                            with gr.Tab("Fondo", id="fondo"):
                                suelo = gr.Radio([(v, k) for k, v in SUELOS.items()], value="estudio",
                                                 label="Suelo")
                                with gr.Group(visible=False) as grupo_original:
                                    gr.Markdown("Se conserva el suelo real de la foto y sólo la pared "
                                                "pasa a negro. El encuadre no sale de la foto.")
                                    suelo_ajuste = gr.Slider(-0.5, 0.5, 0.0, step=0.01,
                                                             label="Ajuste de la línea suelo-pared",
                                                             info="+ la sube, − la baja (si la detección no es exacta)")
                                with gr.Group() as grupo_horizonte:
                                    gr.Markdown("Paso del suelo a la pared, según la perspectiva de la peana; "
                                                "se desenfoca más cuanto más lejos queda la pared.")
                                    horizonte = gr.Slider(0, 1, 0.0, step=0.01, label="Intensidad del horizonte",
                                                          info="Sólo suelo de estudio: 0 = negro continuo")
                                    h_distancia = gr.Slider(0.5, 10, 3.0, step=0.1, label="Distancia de la pared",
                                                            info="En diámetros de peana detrás de la figura")
                                    h_desenfoque = gr.Slider(0, 3, 0.5, step=0.05, label="Desenfoque de la línea")
                                    h_suelo = gr.Slider(0, 1, 0.5, step=0.01, label="Luminosidad del suelo")
                                    h_altura = gr.Slider(-0.5, 0.5, 0.0, step=0.01, label="Ajuste fino de la altura",
                                                         info="Por si la perspectiva estimada no convence")
                            with gr.Tab("Encuadre", id="encuadre"):
                                reencuadrar = gr.Checkbox(True, label="Centrar la figura (sin reescalarla)")
                                margen = gr.Slider(0, 0.5, 0.12, step=0.01, label="Margen")
                                proporcion = gr.Dropdown(["original", *PROPORCIONES], value="original",
                                                         label="Proporción", info="Sin carrusel")
                                carrusel = gr.Radio([("No", 0), ("Auto", CARRUSEL_AUTO), ("2 partes", 2), ("3 partes", 3),
                                                     ("4 partes", 4), ("5 partes", 5), ("6 partes", 6)],
                                                    value=0, label="Carrusel de Instagram",
                                                    info="Imagen N:1 dividida en N cuadrados que, al deslizar, "
                                                         "se ven como una sola imagen continua. «Auto» elige el número de "
                                                         "partes con el que las minis ocupan más área")
                                individuales = gr.Checkbox(False, label="Fotos individuales de cada figura",
                                                           info="Si hay varias figuras, además de la foto de grupo "
                                                                "se recorta una por figura con la misma proporción "
                                                                "(1:1 en carrusel)")
                                superres = gr.Radio([("No", 0), ("×2", 2), ("×4", 4)], value=0,
                                                    label="Super-resolución (IA) de las fotos individuales",
                                                    info="Desactivada por defecto. Más nitidez en los recortes "
                                                         "pequeños, pero la IA reinterpreta los detalles finos. "
                                                         "Tarda unos segundos por figura; máximo 4096 px. Si la "
                                                         "foto tiene una sola figura, se amplía la foto madre")
                                superres_grupo = gr.Checkbox(False, label="Aplicar también a la foto de grupo y al carrusel",
                                                             info="Con ×2 o ×4. La foto «madre» suele ser grande: puede "
                                                                  "tardar bastante y nunca pasa de 4096 px")

                    # ---------------- Visor ----------------
                    with gr.Column(scale=3, min_width=480):
                        with gr.Tabs(elem_id="visor-tabs"):
                            with gr.Tab("Antes / después", id="comparar"):
                                # PNG (sin pérdida): con el WebP por defecto la compresión borra los
                                # detalles finos y no se aprecia la super-resolución.
                                comparador = gr.ImageSlider(show_label=False, type="pil", elem_id="comparador",
                                                            format="png")
                            with gr.Tab("Máscara", id="mascara_tab"):
                                mascara = gr.Image(show_label=False, type="pil", elem_id="mascara")
                            with gr.Tab("Carrusel", id="carrusel_tab"):
                                galeria = gr.Gallery(show_label=False, columns=4, object_fit="contain",
                                                     elem_id="galeria", allow_preview=True)
                            with gr.Tab("Individuales", id="individuales_tab"):
                                galeria_ind = gr.Gallery(show_label=False, columns=4, object_fit="contain",
                                                         elem_id="galeria-ind", allow_preview=True)
                        descarga = gr.DownloadButton("Descargar resultado (PNG sin pérdida; ZIP si hay carrusel o individuales)",
                                                     variant="primary")
                        guardado = gr.Markdown(elem_id="guardado")
                        with gr.Row(elem_id="fila-carpeta"):
                            carpeta = gr.Textbox(label="Carpeta de guardado (se recuerda para la próxima vez)",
                                                 scale=5, max_lines=1, elem_id="carpeta",
                                                 placeholder="Escribe o pega una ruta, o pulsa Elegir…")
                            b_elegir = gr.Button("Elegir…", scale=0, min_width=90, size="sm")
                            b_abrir = gr.Button("Abrir", scale=0, min_width=80, size="sm")

            with gr.Tab("Varias fotos", id="varias"):
                gr.Markdown("Se procesan con los ajustes elegidos en la pestaña **Una foto**, y el ZIP "
                            "se guarda en la carpeta de guardado indicada allí.")
                with gr.Row(equal_height=True):
                    lote = gr.File(file_count="multiple", file_types=["image", ".heic", ".heif"],
                                   label="Fotos", scale=2)
                    with gr.Column(scale=1, min_width=260):
                        boton_lote = gr.Button("Procesar todas", variant="primary")
                        zip_salida = gr.File(label="ZIP con los resultados")
                        guardado_lote = gr.Markdown()


    with gr.Column(visible=False) as pantalla_publicar:
        cargar_listas_ig, salidas_listas_ig, entradas_listas_ig = publicar_ui.construir(carpeta_fotos)

    ajustes = [halo, vineteado, sombra, reflejo, caida, oscurecer, dominante, negro, reencuadrar,
               margen, proporcion, descontaminar, suelo, suelo_ajuste, horizonte, h_distancia, h_desenfoque,
               h_suelo, h_altura, carrusel, individuales, superres, superres_grupo, nitidez]
    entradas = [entrada, modelo, huecos, *ajustes]
    salidas = [comparador, mascara, descarga, guardado, galeria, galeria_ind]
    boton.click(procesar_desde_ui, entradas, salidas)
    entrada.change(procesar_desde_ui, entradas, salidas)
    entrada.clear(limpiar, None, salidas)
    # "always_last": al arrastrar un control sólo se procesa el último valor, y
    # también reacciona cuando se escribe el número en la casilla.
    for c in [*ajustes, modelo, huecos]:
        c.change(procesar_desde_ui, entradas, salidas, trigger_mode="always_last", show_progress="minimal")
    controles = [modelo, huecos, *ajustes]  # mismo orden que perfiles.CAMPOS
    suelo.change(lambda v: (gr.update(visible=v == "original"), gr.update(visible=v != "original")),
                 suelo, [grupo_original, grupo_horizonte], queue=False)
    # Al arrancar, los desplegables de Instagram se rellenan desde los .md de la librería.
    demo.load(cargar_listas_ig, entradas_listas_ig, salidas_listas_ig, queue=False)
    demo.load(al_abrir, None, [*controles, perfil, estado_perfiles, apariencia, carpeta]) \
        .then(None, apariencia, None, js=APLICAR_APARIENCIA)
    # Por la cola (no queue=False): sólo así Gradio muestra los avisos gr.Info/gr.Warning.
    carpeta.submit(cambiar_carpeta, carpeta, carpeta)
    carpeta.blur(cambiar_carpeta, carpeta, carpeta)
    b_elegir.click(elegir_carpeta, carpeta, carpeta)
    b_abrir.click(abrir_carpeta, None, None, queue=False)
    apariencia.input(guardar_apariencia, apariencia, None, js=APLICAR_APARIENCIA, queue=False)
    b_aplicar.click(aplicar_perfil, perfil, [*controles, estado_perfiles]) \
        .then(procesar_desde_ui, entradas, salidas)
    b_guardar.click(guardar_perfil, [nombre_perfil, con_al_abrir, *controles],
                    [perfil, nombre_perfil, estado_perfiles])
    nombre_perfil.submit(guardar_perfil, [nombre_perfil, con_al_abrir, *controles],
                         [perfil, nombre_perfil, estado_perfiles])
    b_al_abrir.click(usar_al_abrir, perfil, estado_perfiles)
    b_borrar.click(borrar_perfil, perfil, [perfil, estado_perfiles])
    boton_cerrar.click(cerrar_aplicacion, None, boton_cerrar, js=AVISO_CIERRE, queue=False)
    pantallas = [pantalla_inicio, pantalla_procesar, pantalla_publicar, titulo, boton_inicio]
    b_ir_procesar.click(lambda: ir_a("procesar"), None, pantallas, queue=False)
    b_ir_publicar.click(lambda: ir_a("publicar"), None, pantallas, queue=False) \
        .then(cargar_listas_ig, entradas_listas_ig, salidas_listas_ig, queue=False)
    boton_inicio.click(lambda: ir_a("inicio"), None, pantallas, queue=False)
    boton_lote.click(procesar_lote, [lote, modelo, huecos, *ajustes], [zip_salida, guardado_lote])


if __name__ == "__main__":
    # Si se arranca en segundo plano (p. ej. desde el lanzador), el shell hace que
    # se ignore Ctrl + C; se restaura para que el botón "Cerrar aplicación" funcione.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    # Las texturas de suelo se generan en segundo plano para que el primer uso sea inmediato.
    from fotos_minis.suelo import precargar
    threading.Thread(target=precargar, daemon=True).start()
    demo.queue(default_concurrency_limit=1).launch(css=CSS, head=ZOOM_IMAGENES)
