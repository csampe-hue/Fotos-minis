"""Publicaciones de Instagram (@sampepainting): hashtags, menciones, texto e historias."""

import json
from datetime import date

import numpy as np
import pytest
from PIL import Image

from fotos_minis import instagram as ig


@pytest.fixture(autouse=True)
def entorno(tmp_path, monkeypatch):
    monkeypatch.setenv("FOTOS_MINIS_PERFILES", str(tmp_path / "conf" / "perfiles.json"))


def _foto(tmp_path, nombre="mini.png", color=(30, 60, 200)):
    arr = np.zeros((600, 400, 3), np.uint8)
    arr[150:450, 120:280] = color
    ruta = tmp_path / nombre
    Image.fromarray(arr).save(ruta)
    return str(ruta)


def test_hashtags_bloque_principal_y_limite():
    d = ig.Datos(epoca="ww2", juego="boltaction", pinturas="Vallejo", fecha=date(2026, 12, 1))
    h = ig.hashtags(d)
    assert h[:5] == ["#boltaction", "#28mmwargaming", "#historicalwargaming", "#miniaturepainting",
                     "#sampepainting"]
    assert 10 <= len(h) <= ig.MAX_AUTOMATICOS
    assert "#vallejo" in h
    assert len({x.lower() for x in h}) == len(h)


def test_hashtags_scifi_y_wipwednesday_solo_en_miercoles():
    miercoles, jueves = date(2026, 12, 2), date(2026, 12, 3)
    d = ig.Datos(epoca="scifi", juego="warhammer40k", en_curso=True, fecha=miercoles)
    h = ig.hashtags(d)
    assert h[1:3] == ["#28mmminiatures", "#warhammercommunity"]
    assert "#wipwednesday" in h
    d.fecha = jueves
    assert "#wipwednesday" not in ig.hashtags(d)


def test_menciones_y_hashtags_se_normalizan():
    assert ig.normalizar_menciones("@Victrix, footsore  @victrix bad!handle") == ["@Victrix", "@footsore"]
    assert ig.normalizar_hashtags("#saga, Vikings #saga") == ["#saga", "#Vikings"]


def test_preferentes_mas_usados_y_ultimos_a_mano():
    ig.registrar_uso(["@victrix"], ["#saga", "#vikings"], [], momento=1)
    ig.registrar_uso([], ["#saga", "#dalriada"], ["#dalriada"], momento=2)
    ig.registrar_uso([], ["#raid"], ["#raid"], momento=3)
    pref = ig.hashtags_preferentes(excluir=["#vikings"])
    assert pref[:2] == ["#raid", "#dalriada"]            # últimos a mano primero
    assert "#saga" in pref and "#vikings" not in pref    # el más usado; los automáticos fuera
    assert "@victrix" in ig.menciones_conocidas()


def test_cuentas_recordadas_por_fabricante():
    ig.recordar_cuentas("Victrix", ["victrixltd"])
    assert ig.menciones_recordadas("victrix") == ["@victrixltd"]
    assert ig.menciones_recordadas("Otro") == []


def test_juntar_hashtags_no_pasa_de_30():
    muchos = [f"#t{i}" for i in range(40)]
    assert len(ig.juntar_hashtags(muchos[:15], muchos[10:25], muchos[20:])) == ig.MAX_INSTAGRAM


def test_caption_plantilla_estructura():
    d = ig.Datos(miniatura="Gaesatae warband", fabricante="Victrix", menciones=["@victrixltd"],
                 epoca="antiguedad", juego="hailcaesar", ejercito="Gallic army",
                 tecnicas="blue woad tattoos", fecha=date(2026, 12, 1))
    p = ig.caption_plantilla(d, 3)
    assert len(p.hook) <= ig.LIMITE_HOOK
    assert p.caption.startswith(p.texto)
    partes = p.caption.split("\n\n")
    assert partes[-2] == "@victrixltd" and partes[-1].startswith("#hailcaesar")
    assert "Carrusel de 3" in p.formato and len(p.musica) == 3


def test_caption_con_claude_simulado(tmp_path):
    class Bloque:
        type = "text"
        text = json.dumps({"hook": "Half-naked Gauls charging into Hail Caesar.", "body": ["Painted for my army."],
                           "question": "Woad or no woad?", "alt_text": "Three painted Gaul miniatures.",
                           "story_titles": ["The warband", "the spear"], "format": "carousel"})

    class Respuesta:
        stop_reason = "end_turn"
        content = [Bloque()]

    class Cliente:
        class messages:  # noqa: N801
            @staticmethod
            def create(**kw):
                assert kw["model"] == ig.MODELO_CLAUDE
                assert kw["messages"][0]["content"][0]["type"] == "image"
                return Respuesta()

    d = ig.Datos(miniatura="Gaesatae", epoca="antiguedad", juego="hailcaesar", menciones=["@victrixltd"])
    p = ig.caption_claude(d, [_foto(tmp_path)], cliente=Cliente())
    assert p.origen == "Claude (API)" and p.titulos_historia == ["THE WARBAND", "THE SPEAR"]
    assert "Woad or no woad?\n\n@victrixltd\n\n#hailcaesar" in p.caption


def test_sin_claude_usa_plantilla(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(ig, "caption_claude", lambda *a, **k: pytest.fail("sin clave no se usa la API"))
    monkeypatch.setattr(ig, "caption_claude_code",
                        lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no encuentro Claude Code")))
    p = ig.preparar(ig.Datos(miniatura="Tercio"), [_foto(tmp_path)])
    assert p.origen == "plantilla" and "no encuentro Claude Code" in p.aviso and "claude.ai" in p.aviso


def test_caption_con_claude_code_simulado(tmp_path):
    vistas = {}

    class Resultado:
        returncode = 0
        stderr = ""
        stdout = json.dumps({"type": "result", "is_error": False, "structured_output": {
            "hook": "Tercio pikemen, ready to push.", "body": ["My first tercio."], "question": "Pike or shot?",
            "alt_text": "Painted pikemen.", "story_titles": ["the tercio"], "format": "single photo"}})

    def ejecutar(orden, **kw):
        vistas["orden"] = orden
        carpeta = orden[orden.index("--add-dir") + 1]
        vistas["fotos"] = sorted(p.name for p in __import__("pathlib").Path(carpeta).glob("*.jpg"))
        return Resultado()

    d = ig.Datos(miniatura="Tercio", menciones=["@playmotercios"], juego="pikeandshotte", epoca="renacimiento")
    p = ig.caption_claude_code(d, [_foto(tmp_path)], ejecutable="claude", ejecutar=ejecutar)
    orden = vistas["orden"]
    assert orden[:2] == ["claude", "-p"] and "--json-schema" in orden and orden[orden.index("--tools") + 1] == "Read"
    assert vistas["fotos"] == ["foto_01.jpg"]
    assert p.origen == "Claude Code" and "Pike or shot?\n\n@playmotercios\n\n#pikeandshotte" in p.caption


def test_prompt_para_claude_ai():
    texto = ig.prompt_para_claude_ai(ig.Datos(miniatura="Gaesatae", ejercito="Gallic army"), 3)
    assert "Gaesatae" in texto and "Photos attached: 3" in texto and "No mentions, no hashtags" in texto


def test_historias_y_exportar(tmp_path):
    fotos = [_foto(tmp_path, f"{i}.png") for i in range(3)]
    pantallas = ig.historias(fotos, ["WARBAND", "THE SPEAR"], "Gallic army", "Hail Caesar")
    assert len(pantallas) == 3 and all(p.size == ig.TAM_HISTORIA for p in pantallas)
    r, g, b = ig.color_acento(Image.open(fotos[0]))
    assert b > r and b > g                               # el azul de la figura
    d = ig.Datos(miniatura="Gaesatae warband")
    pub = ig.caption_plantilla(d, 3)
    carpeta = ig.exportar(tmp_path / "salida", d, pub, fotos, pantallas, hoy=date(2026, 12, 1))
    assert carpeta.name == "2026-12-01 Gaesatae warband"
    assert sorted(p.name for p in carpeta.glob("*.jpg")) == ["01.jpg", "02.jpg", "03.jpg"]
    assert len(list(carpeta.glob("historia_*.png"))) == 3
    assert pub.caption in (carpeta / "publicacion.txt").read_text(encoding="utf-8")
    assert pub.hook in ig.captions_anteriores(tmp_path / "salida")


def test_desplegable_de_menciones_con_libreria_y_nuevas(tmp_path, monkeypatch):
    base = tmp_path / "lib.md"
    base.write_text("- Warlord Games: @warlordgames (comprobar)\n- Victrix: @victrixltd\n", encoding="utf-8")
    monkeypatch.setenv("FOTOS_MINIS_LIBRERIA_IG", str(base))
    opciones = dict((v, k) for k, v in ig.catalogo_menciones())
    assert opciones["@warlordgames"] == "Warlord Games · @warlordgames (comprobar)"
    assert opciones["@victrixltd"] == "Victrix · @victrixltd"
    assert ig.menciones_recordadas("victrix") == ["@victrixltd"]     # de la librería
    assert ig.anadir_cuentas(["@victrixltd", "footsoreminiatures"]) == ["@footsoreminiatures"]
    assert "@footsoreminiatures" in dict((v, k) for k, v in ig.catalogo_menciones())
    ig.registrar_uso(["@warlordgames"], [], [])
    primero = ig.catalogo_menciones()[0]
    assert primero == ("Warlord Games · @warlordgames", "@warlordgames")   # usada: arriba y sin aviso


def test_libreria_md_se_lee_en_cada_consulta(tmp_path, monkeypatch):
    md = tmp_path / "librerias-hashtags-y-cuentas.md"
    md.write_text("# Librería\n\n## Fabricantes\n- Warlord Games: @warlordgames\n"
                  "- **Victrix** — @victrixltd\n\n## SAGA\n#sagawargames #dalriada #vikings\n",
                  encoding="utf-8")
    monkeypatch.setenv("FOTOS_MINIS_LIBRERIA_IG", str(md))
    cuentas_, etiquetas = ig.leer_libreria()
    assert [(c["nombre"], c["handle"]) for c in cuentas_] == [("Warlord Games", "@warlordgames"),
                                                              ("Victrix", "@victrixltd")]
    assert etiquetas == ["#sagawargames", "#dalriada", "#vikings"]
    assert ("Victrix · @victrixltd", "@victrixltd") in ig.catalogo_menciones()
    assert "#dalriada" in ig.catalogo_hashtags()
    # Al actualizar el .md, la app lo ve sin reiniciar.
    md.write_text(md.read_text(encoding="utf-8") + "- Footsore: @footsoreminiatures #footsore\n", encoding="utf-8")
    assert "@footsoreminiatures" in [v for _, v in ig.catalogo_menciones()]
    assert "#footsore" in ig.catalogo_hashtags()


def test_libreria_y_guia_por_defecto(monkeypatch):
    monkeypatch.delenv("FOTOS_MINIS_LIBRERIA_IG", raising=False)
    assert ig.ruta_libreria() == ig.LIBRERIA_POR_DEFECTO
    cuentas_, etiquetas = ig.leer_libreria()
    por_handle = {c["handle"]: c for c in cuentas_}
    assert len(cuentas_) > 150 and "@sampepainting" not in por_handle
    assert por_handle["@warlordgames"]["nombre"] == "Warlord Games"
    assert por_handle["@vallejominiatures"]["comprobar"]
    assert "#sampepainting" in etiquetas and "#sagagame" not in etiquetas    # retirado
    assert ig.menciones_recordadas("Victrix") == ["@victrixlimited"]
    assert ig.leer_guia()


def test_formatos_de_la_libreria(tmp_path):
    md = tmp_path / "lib.md"
    md.write_text(
        "# Librería — @sampepainting\n"
        "Fuente: lista de seguidos de @alguien (prosa, no cuenta).\n"
        "### 2.1 Fabricantes\n"
        "| Cuenta | Nombre | Notas |\n|---|---|---|\n"
        "| @warlordgames | Warlord Games | Bolt Action |\n"
        "| **Patrón** | @otra_en_prosa publica 18 hashtags |\n"
        "### 2.4 Escenografía y terreno\n"
        "@sarissaprecision (MDF) · @make_it_epic (peanas épicas)\n"
        "### 2.5 Pinturas\n"
        "@vallejominiatures (comprobar que es la oficial) · @scale75\n"
        "### 2.9 Pintores\n"
        "- **Histórico:** @wargame_torino (28mm WWII) · @sagas_of_history\n"
        "### Retirados\n- #sagagame → #sagawargames\n",
        encoding="utf-8")
    cuentas_, etiquetas = ig.leer_libreria(md)
    assert [(c["handle"], c["nombre"], c["comprobar"]) for c in cuentas_] == [
        ("@warlordgames", "Warlord Games", False),
        ("@sarissaprecision", "Escenografía y terreno", False),
        ("@make_it_epic", "Escenografía y terreno", False),
        ("@vallejominiatures", "Pinturas", True),
        ("@scale75", "Pinturas", False),
        ("@wargame_torino", "Histórico", False),
        ("@sagas_of_history", "Histórico", False),
    ]
    assert etiquetas == []


def test_carrusel_se_suma_ordena_y_quita():
    pytest.importorskip("gradio")
    from fotos_minis import publicar_ui as ui
    lista = ui.anadir_fotos([], ["a.jpg", "b.png"])
    lista = ui.anadir_fotos(lista, ["c.jpg", "a.jpg", "nota.txt"])          # se suman, sin repetir
    assert lista == ["a.jpg", "b.png", "c.jpg"]
    lista, i = ui.mover_foto(lista, 2, -1)
    assert lista == ["a.jpg", "c.jpg", "b.png"] and i == 1
    lista, i = ui.mover_foto(lista, 0, -1)                                    # ya es la primera
    assert lista[0] == "a.jpg" and i == 0
    lista, i = ui.quitar_foto(lista, 2)
    assert lista == ["a.jpg", "c.jpg"] and i == 1
    muchas = ui.anadir_fotos([], [f"{k}.jpg" for k in range(30)])
    assert len(muchas) == ui.MAX_CARRUSEL


def test_reglamentos_filtrados_por_epoca_y_desde_la_libreria(tmp_path, monkeypatch):
    monkeypatch.delenv("FOTOS_MINIS_LIBRERIA_IG", raising=False)
    scifi = [k for _, k in ig.juegos_para("scifi")]
    assert "starwarslegion" in scifi and "infinity" in scifi and "boltaction" not in scifi
    assert scifi[-1] == "otro"
    assert "boltaction" in [k for _, k in ig.juegos_para("ww2")]
    todos = [k for _, k in ig.juegos_para("ww2", todos=True)]
    assert {"starwarslegion", "testofhonour", "bloodonthesands"} <= set(todos)
    # Un reglamento nuevo en el apartado «Reglamentos» del .md aparece (en todas las épocas).
    md = tmp_path / "lib.md"
    md.write_text("### Reglamentos (como hashtag)\n#boltaction #lionrampant\n", encoding="utf-8")
    monkeypatch.setenv("FOTOS_MINIS_LIBRERIA_IG", str(md))
    assert ("#lionrampant", "lionrampant") in ig.juegos_para("medieval")
    assert ig.hashtags(ig.Datos(juego="lionrampant", epoca="medieval"))[0] == "#lionrampant"
    # Sin hashtag propio en la librería no se inventa: el bloque principal empieza por #wargaming.
    assert ig.hashtags(ig.Datos(juego="incountry", epoca="moderno"))[0] == "#wargaming"


def test_tabla_de_reglamentos_del_md(tmp_path, monkeypatch):
    monkeypatch.delenv("FOTOS_MINIS_LIBRERIA_IG", raising=False)
    j = ig.juegos()
    assert j["spectreoperations"] == {"nombre": "Spectre Operations", "hashtag": "#spectreminiatures",
                                      "epocas": ["moderno"], "cuenta": "@spectreminiatures"}
    assert ("Spectre Operations", "spectreoperations") in ig.juegos_para("moderno")
    assert ig.hashtags(ig.Datos(juego="spectreoperations", epoca="moderno"))[0] == "#spectreminiatures"
    # La tabla no estropea los nombres de las cuentas.
    cuentas_ = {c["handle"]: c["nombre"] for c in ig.leer_libreria()[0]}
    assert cuentas_["@warlordgames"] == "Warlord Games"
    # Una fila nueva en el .md aparece sin tocar el código.
    md = tmp_path / "lib.md"
    md.write_text("### Reglamentos para la app\n| Reglamento | Hashtag | Épocas | Cuenta |\n|---|---|---|---|\n"
                  "| Lion Rampant | #lionrampant | medieval | @osprey |\n| Frostgrave | | fantasía |  |\n",
                  encoding="utf-8")
    monkeypatch.setenv("FOTOS_MINIS_LIBRERIA_IG", str(md))
    assert [n for n, _ in ig.juegos_para("medieval")] == ["Lion Rampant", "Otro"]
    assert [n for n, _ in ig.juegos_para("fantasia")] == ["Frostgrave", "Otro"]
    assert ig._epocas_de("históricas") == ig.HISTORICAS and ig._epocas_de("Japón, ww2") == ["japon", "ww2"]


def test_registro_incluye_onna_bugeisha_y_guarda(tmp_path, monkeypatch):
    from datetime import date
    from fotos_minis import instagram as ig
    monkeypatch.setenv("FOTOS_MINIS_PERFILES", str(tmp_path / "perfiles.json"))
    reg = ig.leer_registro()
    assert reg[0]["titulo"] == "Onna Bugeisha"
    assert reg[0]["enlace"].startswith("https://www.instagram.com/sampepainting/p/")
    ig.anadir_al_registro("Late Roman cavalry", "Hail Caesar", "Carrusel 5 fotos", "https://x.test/p/1",
                          hoy=date(2026, 12, 1))
    ig.anadir_al_registro("Late Roman cavalry", "Hail Caesar", "Carrusel 6 fotos", "https://x.test/p/1",
                          hoy=date(2026, 12, 1))
    reg = ig.leer_registro()
    assert [e["titulo"] for e in reg] == ["Late Roman cavalry", "Onna Bugeisha"]
    assert reg[0]["formato"] == "Carrusel 6 fotos"
    tabla = ig.tabla_registro()
    assert "Onna Bugeisha" in tabla and "[Abrir](https://x.test/p/1)" in tabla
    import pytest
    with pytest.raises(ValueError):
        ig.anadir_al_registro("x", "", "", "http://inseguro")


def test_historia_preparada_por_claude(tmp_path):
    from fotos_minis import instagram as ig
    r = {"hook": "Three new blades.", "body": ["For Test of Honour."], "question": "Spear, shadow or sword?",
         "alt_text": "Three samurai women.", "format": "carousel",
         "story": {"frames": [{"photo": 3, "title": "Onna Bugeisha", "subtitle": "new on my painting table"},
                              {"photo": 1, "title": "the spear", "subtitle": "onna-musha"},
                              {"photo": 9, "title": "fuera", "subtitle": ""}],
                   "poll_options": ["Spear", "Shadow", "Sword"]}}
    p = ig._publicacion_de(ig.Datos(miniatura="Onna Bugeisha"), r, 3, "Claude Code")
    assert p.historia == [(3, "ONNA BUGEISHA", "new on my painting table"), (1, "THE SPEAR", "onna-musha")]
    assert p.titulos_historia == ["ONNA BUGEISHA", "THE SPEAR"] and p.encuesta == ["Spear", "Shadow", "Sword"]
    texto = ig.guion_a_texto(p.historia)
    assert texto.splitlines()[0] == "3 | ONNA BUGEISHA | new on my painting table"
    # Editado a mano: líneas sólo con título usan la foto de su posición; las que no existen se descartan.
    assert ig.leer_guion(texto + "\n7 | NO", 3) == p.historia
    assert ig.leer_guion("the cover\nthe sword | katana", 3) == [(1, "THE COVER", ""), (2, "THE SWORD", "katana")]
    assert ig.leer_guion(texto, 2) == [(1, "THE SPEAR", "onna-musha")]
    assert "Spear / Shadow / Sword" in ig.instrucciones_historia([], p.pregunta, encuesta=p.encuesta)
    assert "story" in ig.ESQUEMA["required"]


def test_historias_con_guion(tmp_path):
    from fotos_minis import instagram as ig
    from PIL import Image
    rutas = []
    for i, c in enumerate([(200, 0, 0), (0, 200, 0)]):
        r = tmp_path / f"c{i}.jpg"
        Image.new("RGB", (400, 300), c).save(r)
        rutas.append(str(r))
    pantallas = ig.historias(rutas, ["X"], "sub", "Test of Honour", guion=[(2, "PORTADA", "a"), (1, "B", "")])
    assert len(pantallas) == 2 and all(p.size == (1080, 1920) for p in pantallas)
    assert pantallas[0].getpixel((540, 1000))[1] > 150   # la portada usa la foto 2 (verde)


def test_buscar_claude_code(tmp_path, monkeypatch):
    import os
    from fotos_minis import instagram as ig, preferencias
    monkeypatch.setenv("FOTOS_MINIS_PERFILES", str(tmp_path / "perfiles.json"))
    monkeypatch.delenv("FOTOS_MINIS_CLAUDE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "vacio"))
    monkeypatch.setenv("SHELL", "/bin/false")
    monkeypatch.setattr(ig.Path, "home", classmethod(lambda cls: tmp_path))

    def programa(ruta, version="2.1.0 (Claude Code)"):
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text(f"#!/bin/sh\necho '{version}'\n")
        os.chmod(ruta, 0o755)
        return ruta

    assert ig.buscar_claude_code() is None
    # La app de escritorio: su ejecutable «Claude» no vale; la copia de Claude Code que descarga, sí.
    programa(tmp_path / "Applications/Claude.app/Contents/MacOS/Claude", "Electron")
    escritorio = programa(tmp_path / "Library/Application Support/Claude/claude-code/2.1.0/claude")
    assert ig.buscar_claude_code() == str(escritorio)
    # Una instalación habitual tiene prioridad, y la ruta indicada a mano, más aún.
    local = programa(tmp_path / ".local/bin/claude")
    assert ig.buscar_claude_code() == str(local)
    propio = programa(tmp_path / "otro/claude")
    assert preferencias.fijar_claude_code(str(propio)) == str(propio)
    assert ig.buscar_claude_code() == str(propio)
    with pytest.raises(ValueError):
        preferencias.fijar_claude_code(str(tmp_path / "no/existe"))


def test_desplegable_de_fabricantes_libreria_y_usados():
    ig.recordar_cuentas("Bob Sculpts", ["@bobsculpts"])
    opciones = ig.fabricantes_conocidos()
    nombres = [v for _, v in opciones]
    assert "Warlord Games" in nombres and "Zenit Miniatures" in nombres     # librería: fabricantes
    assert "@hokusa_3d_designs" in nombres                                 # diseñadores 3D sin nombre
    assert "Bob Sculpts" in nombres                                        # usados antes
    assert "Sarissa Precision" not in nombres and "@sarissaprecision" not in nombres   # escenografía no
    assert ("Warlord Games · @warlordgames", "Warlord Games") in opciones


def test_menciones_del_fabricante_conocido_y_nuevo():
    assert ig.menciones_de_fabricante("Warlord Games") == (["@warlordgames"], False)
    assert ig.menciones_de_fabricante("@hokusa_3d_designs") == (["@hokusa_3d_designs"], False)
    assert ig.menciones_de_fabricante("Bob Sculpts @bob.sculpts") == (["@bob.sculpts"], True)
    assert ig.menciones_de_fabricante("Ñandú Miniatures") == (["@nanduminiatures"], True)
    assert ig.menciones_de_fabricante("") == ([], False)


def test_mencion_repetida_se_queda_en_el_texto_y_no_al_final():
    texto = "Miniature by @Hokusa_3d_designs.\n\nWhich one?"
    cap = ig.unir_caption(texto, ["@hokusa_3d_designs", "@zenitminiatures", "@ZenitMiniatures"], ["#saga"])
    assert cap == texto + "\n\n@zenitminiatures\n\n#saga"
    assert ig.unir_caption("Thanks @zenitminiatures", ["@zenitminiatures"], []) == "Thanks @zenitminiatures"


def test_enfoque_libre_llega_a_claude(tmp_path):
    enfoque = "céntrate en el contraste del tartán; es mi primera banda para SAGA"
    d = ig.Datos(miniatura="Gaesatae", enfoque=enfoque)
    assert enfoque in ig._pedido(d, 2) and "direction for this post" in ig._pedido(d, 2)
    assert "direction for this post" not in ig._pedido(ig.Datos(miniatura="Gaesatae"), 2)
    assert enfoque in ig.prompt_para_claude_ai(d, 2)
    vistas = {}

    class Resultado:
        returncode = 0
        stderr = ""
        stdout = json.dumps({"is_error": False, "structured_output": {
            "hook": "h", "body": [], "question": "q?", "alt_text": "", "format": ""}})

    def ejecutar(orden, **kw):
        vistas["pedido"] = orden[orden.index("-p") + 1]
        return Resultado()

    ig.caption_claude_code(d, [_foto(tmp_path)], ejecutable="claude", ejecutar=ejecutar)
    assert enfoque in vistas["pedido"]
    # La plantilla no copia el enfoque tal cual en el texto: es una indicación para Claude.
    assert enfoque not in ig.caption_plantilla(d, 1).caption


# --- Auditoría (ronda 1) ---------------------------------------------------- #

def test_reglamento_otro_da_su_hashtag():
    d = ig.Datos(miniatura="Wizard", epoca="fantasia", juego="otro", juego_otro="Frostgrave")
    assert ig.hashtags(d)[0] == "#frostgrave"


def test_fantasia_no_lleva_hashtags_de_ciencia_ficcion():
    d = ig.Datos(miniatura="Wizard", epoca="fantasia", juego="otro", juego_otro="Frostgrave")
    etiquetas = ig.hashtags(d)
    assert "#scifiminiatures" not in etiquetas and "#fantasyminiatures" in etiquetas[:5]
    gw = ig.hashtags(ig.Datos(epoca="fantasia", juego="oldworld"))
    assert "#warhammercommunity" in gw[:5] and "#scifiminiatures" not in gw


def test_varias_marcas_de_pintura_dan_varios_hashtags():
    etiquetas = ig.hashtags(ig.Datos(pinturas="Vallejo, Army Painter y AK"))
    assert {"#vallejo", "#armypainter", "#ak"} <= set(etiquetas)


@pytest.mark.parametrize("epoca,juego", [("ww2", "boltaction"), ("fantasia", "otro"), ("scifi", "warhammer40k"),
                                         ("japon", "testofhonour")])
def test_hashtags_automaticos_nunca_en_espanol(epoca, juego):
    etiquetas = ig.hashtags(ig.Datos(epoca=epoca, juego=juego, juego_otro="Frostgrave", en_curso=True))
    assert "#pintarminiaturas" not in etiquetas and "#wargamesespaña" not in etiquetas
    assert all(h.isascii() for h in etiquetas)


def test_volver_a_guardar_no_deja_fotos_ni_pantallas_viejas(tmp_path):
    fotos = [_foto(tmp_path, f"{i}.png") for i in range(3)]
    d = ig.Datos(miniatura="Gaesatae warband")
    pub = ig.caption_plantilla(d, 3)
    pantallas = ig.historias(fotos, ["WARBAND"])
    ig.exportar(tmp_path / "salida", d, pub, fotos, pantallas, hoy=date(2026, 12, 1))
    carpeta = ig.exportar(tmp_path / "salida", d, pub, fotos[:1], pantallas[:1], hoy=date(2026, 12, 1))
    assert sorted(p.name for p in carpeta.glob("*.jpg")) == ["01.jpg"]
    assert sorted(p.name for p in carpeta.glob("historia_*.png")) == ["historia_01.png"]


def test_con_mas_de_6_fotos_el_guion_solo_usa_las_que_ve_claude(tmp_path):
    fotos = [_foto(tmp_path, f"{i}.png") for i in range(9)]
    pedido = {}

    class Resultado:
        returncode = 0
        stderr = ""
        stdout = json.dumps({"type": "result", "is_error": False, "structured_output": {
            "hook": "Nine samurai.", "body": [], "question": "Which one?", "alt_text": "Samurai.",
            "story": {"frames": [{"photo": 1, "title": "CLAN", "subtitle": "x"},
                                 {"photo": 8, "title": "UNSEEN", "subtitle": "y"}], "poll_options": []},
            "format": "carousel"}})

    def ejecutar(orden, **kw):
        pedido["texto"] = orden[2]
        return Resultado()

    p = ig.caption_claude_code(ig.Datos(miniatura="Samurai"), fotos, ejecutable="claude", ejecutar=ejecutar)
    assert "Photos attached: 6 (the first 6 of a 9-photo carousel)" in pedido["texto"]
    assert [t for _, t, _ in p.historia] == ["CLAN"]
    assert p.formato == "carousel"


# --- Auditoría (ronda 2) ---------------------------------------------------- #

def test_otra_publicacion_con_el_mismo_nombre_va_a_otra_carpeta(tmp_path):
    fotos = [_foto(tmp_path, f"{i}.png") for i in range(2)]
    d = ig.Datos(miniatura="Samurai")
    pub = ig.caption_plantilla(d, 2)
    a = ig.exportar(tmp_path / "s", d, pub, fotos, [], hoy=date(2026, 12, 1), ident="A")
    (a / "notas_mias.txt").write_text("mío")
    otra = ig.exportar(tmp_path / "s", d, pub, fotos[:1], [], hoy=date(2026, 12, 1), ident="B")
    assert otra.name == "2026-12-01 Samurai (2)" and len(list(a.glob("*.jpg"))) == 2
    otra_vez = ig.exportar(tmp_path / "s", d, pub, fotos[:1], [], hoy=date(2026, 12, 1), ident="A")
    assert otra_vez == a and sorted(p.name for p in a.glob("*.jpg")) == ["01.jpg"]
    assert (a / "notas_mias.txt").exists()               # los ficheros del usuario no se tocan


def test_si_falla_el_guardado_queda_lo_anterior(tmp_path):
    fotos = [_foto(tmp_path, f"{i}.png") for i in range(3)]
    d = ig.Datos(miniatura="Samurai")
    pub = ig.caption_plantilla(d, 3)
    carpeta = ig.exportar(tmp_path / "s", d, pub, fotos, [], hoy=date(2026, 12, 1), ident="A")
    rota = tmp_path / "rota.jpg"
    rota.write_bytes(b"no es una imagen")
    with pytest.raises(Exception):
        ig.exportar(tmp_path / "s", d, pub, [fotos[0], str(rota)], [], hoy=date(2026, 12, 1), ident="A")
    assert sorted(p.name for p in carpeta.glob("*.jpg")) == ["01.jpg", "02.jpg", "03.jpg"]
    assert [p.name for p in (tmp_path / "s" / "Instagram").iterdir()] == [carpeta.name]   # sin temporales


# --- Auditoría (ronda 3) ---------------------------------------------------- #

def test_carpeta_existente_sin_id_no_se_pisa(tmp_path):
    fotos = [_foto(tmp_path, "0.png")]
    d = ig.Datos(miniatura="Orco")
    vieja = tmp_path / "s" / "Instagram" / "2026-12-01 Orco"
    vieja.mkdir(parents=True)
    (vieja / "02.jpg").write_bytes(b"x")
    (vieja / "publicacion.json").write_text("{corrupto")
    nueva = ig.exportar(tmp_path / "s", d, ig.caption_plantilla(d, 1), fotos, [], hoy=date(2026, 12, 1), ident="A")
    assert nueva.name == "2026-12-01 Orco (2)" and (vieja / "02.jpg").exists()


def test_hashtags_de_texto_libre_en_espanol_no_son_automaticos():
    etiquetas = ig.hashtags(ig.Datos(epoca="fantasia", juego="otro", juego_otro="El Señor de los Anillos",
                                     pinturas="Vallejo y Pinturas Señorío"))
    assert etiquetas[0] == "#wargaming" and "#vallejo" in etiquetas and "#pinturasseñorío" not in etiquetas
