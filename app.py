import io
import re
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from groq import Groq

# PEGA AQUÍ TU CLAVE DE GROQ (la que empieza por gsk_...)
API_KEY = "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"
client = Groq(api_key=API_KEY)

app = FastAPI(title="LogiTrack AI - API Plataforma Logística")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Cargando dataset de 1,000,000 de registros...")
df = pd.read_parquet("dataset_logistica_1M.parquet")

# Precálculo de métricas reales para respuesta instantánea
total_envios = len(df)
entregas_tiempo = int(df["entrega_a_tiempo"].sum())
puntualidad_pct = round(df["entrega_a_tiempo"].mean() * 100, 2)
retrasos_totales = int((~df["entrega_a_tiempo"]).sum())
retrasos_pct = round((retrasos_totales / total_envios) * 100, 2)
anomalias_totales = int(df["anomalia_operativa"].sum())
ganancia_total = float(df["margen_ganancia_cop"].sum())
costo_total = float(df["costo_operativo_total_cop"].sum())
distancia_prom = round(float(df["distancia_km"].mean()), 2)
combustible_total = round(float(df["combustible_consumido_gal"].sum()), 2)

ciudades_origen = df["ciudad_origen"].value_counts().head(5).to_dict()
ciudades_destino = df["ciudad_destino"].value_counts().head(5).to_dict()
categorias_carga = df["categoria_carga"].value_counts().to_dict()
tipos_vehiculo = df["tipo_vehiculo"].value_counts().to_dict()
retrasos_trafico = df.groupby("nivel_trafico")["entrega_a_tiempo"].apply(lambda s: int((~s).sum())).to_dict()
ganancia_ruta = df.groupby("tipo_ruta")["margen_ganancia_cop"].mean().round(0).to_dict()
combustible_vehiculo = df.groupby("tipo_vehiculo")["costo_combustible_cop"].mean().round(0).to_dict()

resumen_global = f"""
RESUMEN DEL DATASET LOGÍSTICO (1,000,000 DE ENVÍOS):
- Total envíos: {total_envios:,}
- Entregas a tiempo: {entregas_tiempo:,} ({puntualidad_pct:.2f}%)
- Entregas con retraso: {retrasos_totales:,} ({retrasos_pct:.2f}%)
- Anomalías operativas detectadas: {anomalias_totales:,}
- Ganancia neta total acumulada: ${ganancia_total:,.0f} COP
- Costo operativo total: ${costo_total:,.0f} COP
- Distancia promedio por envío: {distancia_prom:.2f} km
- Consumo total de combustible: {combustible_total:,.2f} galones
- Envíos por ciudad origen: {ciudades_origen}
- Envíos por ciudad destino: {ciudades_destino}
- Envíos por tipo vehículo: {tipos_vehiculo}
- Envíos por categoría carga: {categorias_carga}
- Retrasos por nivel tráfico: {retrasos_trafico}
- Ganancia promedio por tipo ruta: {ganancia_ruta}
- Costo combustible promedio por vehículo: {combustible_vehiculo}
"""

class Consulta(BaseModel):
    mensaje: str
    rol: str = "Analista de Flota"

historial_chat = []

@app.get("/")
def servir_interfaz():
    return FileResponse("index.html")

@app.get("/api/dashboard")
def obtener_dashboard():
    return {
        "total_envios": f"{total_envios:,}",
        "puntualidad": f"{puntualidad_pct:.1f}%",
        "entregas_tiempo": f"{entregas_tiempo:,}",
        "retrasos": f"{retrasos_totales:,}",
        "retrasos_pct": f"{retrasos_pct:.2f}%",
        "anomalias": f"{anomalias_totales:,}",
        "ganancia_total": f"${ganancia_total/1_000_000_000:.2f}B",
        "ganancia_cop_exacta": f"${ganancia_total:,.0f} COP",
        "combustible_total": f"{combustible_total:,.0f} gal",
        "ciudades_origen": ciudades_origen,
        "categorias_carga": categorias_carga,
        "combustible_vehiculo": combustible_vehiculo,
        "ganancia_ruta": ganancia_ruta,
        "filtros": {
            "ciudades": sorted(df["ciudad_origen"].dropna().unique().tolist()),
            "rutas": sorted(df["tipo_ruta"].dropna().unique().tolist()),
            "traficos": sorted(df["nivel_trafico"].dropna().unique().tolist()),
        }
    }

@app.get("/api/guias")
def buscar_guias(
    q: str = Query("", description="Búsqueda por guía, vehículo o conductor"),
    origen: str = Query("", description="Ciudad origen"),
    ruta: str = Query("", description="Tipo de ruta"),
    trafico: str = Query("", description="Nivel de tráfico"),
    page: int = Query(1, ge=1),
    limit: int = Query(8, ge=1, le=50)
):
    sub = df
    q_clean = q.strip().upper()
    if q_clean:
        mask = (
            sub["codigo_guia"].str.upper().str.contains(q_clean, na=False) |
            sub["id_vehiculo"].str.upper().str.contains(q_clean, na=False) |
            sub["id_conductor"].str.upper().str.contains(q_clean, na=False)
        )
        sub = sub[mask]
    if origen:
        sub = sub[sub["ciudad_origen"] == origen]
    if ruta:
        sub = sub[sub["tipo_ruta"] == ruta]
    if trafico:
        sub = sub[sub["nivel_trafico"] == trafico]

    total_filtrado = len(sub)
    inicio = (page - 1) * limit
    fin = inicio + limit
    cols = [
        "codigo_guia", "fecha_despacho", "ciudad_origen", "ciudad_destino",
        "tipo_vehiculo", "id_vehiculo", "id_conductor", "tipo_ruta",
        "nivel_trafico", "categoria_carga", "distancia_km",
        "costo_operativo_total_cop", "tarifa_cobrada_cop",
        "margen_ganancia_cop", "estado_entrega", "anomalia_operativa"
    ]
    cols_ok = [c for c in cols if c in sub.columns]
    muestra = sub.iloc[inicio:fin][cols_ok].copy()
    muestra["fecha_despacho"] = muestra["fecha_despacho"].astype(str).str.slice(0, 10)

    return {
        "total": total_filtrado,
        "page": page,
        "limit": limit,
        "registros": muestra.to_dict(orient="records")
    }

@app.get("/api/exportar-csv")
def exportar_csv(
    origen: str = "",
    ruta: str = "",
    trafico: str = "",
    q: str = ""
):
    sub = df
    q_clean = q.strip().upper()
    if q_clean:
        sub = sub[
            sub["codigo_guia"].str.upper().str.contains(q_clean, na=False) |
            sub["id_vehiculo"].str.upper().str.contains(q_clean, na=False) |
            sub["id_conductor"].str.upper().str.contains(q_clean, na=False)
        ]
    if origen:
        sub = sub[sub["ciudad_origen"] == origen]
    if ruta:
        sub = sub[sub["tipo_ruta"] == ruta]
    if trafico:
        sub = sub[sub["nivel_trafico"] == trafico]

    buffer = io.StringIO()
    sub.head(500).to_csv(buffer, index=False)
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=LogiTrack_AI_Export_Guias.csv"}
    )

@app.get("/api/reporte-ejecutivo")
def descargar_reporte(ruta: str = "Todas", trimestre: str = "Q4 2026"):
    sub = df if ruta == "Todas" else df[df["tipo_ruta"] == ruta]
    contenido = (
        f"LOGITRACK AI - REPORTE EJECUTIVO DE OPERACIONES ({trimestre})\n"
        f"{'='*62}\n"
        f"Filtro de ruta aplicado: {ruta}\n"
        f"Total de despachos analizados: {len(sub):,}\n"
        f"Entregas a tiempo (OTIF): {sub['entrega_a_tiempo'].mean()*100:.2f}%\n"
        f"Anomalías críticas detectadas: {int(sub['anomalia_operativa'].sum()):,}\n"
        f"Margen neto acumulado: ${sub['margen_ganancia_cop'].sum():,.0f} COP\n"
        f"Costo operativo total: ${sub['costo_operativo_total_cop'].sum():,.0f} COP\n"
        f"Consumo total de combustible: {sub['combustible_consumido_gal'].sum():,.2f} galones\n"
        f"{'='*62}\n"
        f"Conciliado directamente contra dataset_logistica_1M.parquet\n"
    )
    return StreamingResponse(
        iter([contenido]),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename=Reporte_LogiTrack_AI_{trimestre.replace(' ', '_')}.txt"}
    )

@app.post("/api/chat")
def chatear(consulta: Consulta):
    texto = consulta.mensaje
    contexto_extra = ""

    match_guia = re.search(r"GUIA-\d+", texto.upper())
    if match_guia:
        codigo = match_guia.group(0)
        fila = df[df["codigo_guia"] == codigo]
        if not fila.empty:
            cols_clave = [
                "codigo_guia", "fecha_despacho", "ciudad_origen", "ciudad_destino",
                "tipo_ruta", "distancia_km", "categoria_carga", "peso_kg",
                "tipo_vehiculo", "id_vehiculo", "id_conductor", "nivel_trafico",
                "estado_entrega", "entrega_a_tiempo", "anomalia_operativa",
                "costo_operativo_total_cop", "tarifa_cobrada_cop", "margen_ganancia_cop"
            ]
            cols_existentes = [c for c in cols_clave if c in df.columns]
            datos = fila[cols_existentes].iloc[0].to_dict()
            contexto_extra += f"\nDATOS EXACTOS DE LA GUÍA {codigo}:\n{datos}\n"
        else:
            contexto_extra += f"\nLa guía {codigo} no existe en el registro.\n"

    match_veh = re.search(r"VEH-\d+", texto.upper())
    if match_veh:
        veh = match_veh.group(0)
        sub = df[df["id_vehiculo"] == veh]
        if not sub.empty:
            contexto_extra += f"\nVEHÍCULO {veh}: Viajes={len(sub)}, Retrasos={(~sub['entrega_a_tiempo']).sum()}, Combustible={sub['combustible_consumido_gal'].sum():.1f} gal, Alertas mantenimiento={sub['alerta_mantenimiento'].sum()}.\n"

    match_cond = re.search(r"COND-\d+", texto.upper())
    if match_cond:
        cond = match_cond.group(0)
        sub = df[df["id_conductor"] == cond]
        if not sub.empty:
            contexto_extra += f"\nCONDUCTOR {cond}: Viajes={len(sub)}, Puntualidad={sub['entrega_a_tiempo'].mean()*100:.1f}%, Calificación={sub['calificacion_conductor'].mean():.2f}.\n"

    prompt_sistema = f"""Eres el Asistente Inteligente de Logística de la plataforma LogiTrack AI atendiendo al perfil: {consulta.rol}.
Responde en español de forma clara, ejecutiva y directa basándote EXCLUSIVAMENTE en los datos reales proporcionados.
REGLAS DE FORMATO:
1. Escribe en texto plano limpio. NO uses HTML, NO uses Markdown, NO uses asteriscos (**), ni almohadillas (#). Para listas usa guiones simples (-) o numeración (01, 02, 03).
2. NO uses el símbolo aproximado (≈). Escribe porcentajes directos con punto decimal y cifras con coma de miles (ejemplo: 79,701 envíos y 21.7%).

{resumen_global}
{contexto_extra}"""

    historial_chat.append({"role": "user", "content": texto})
    mensajes_enviar = [{"role": "system", "content": prompt_sistema}] + historial_chat[-4:]

    try:
        excluidos = ("whisper", "guard", "tts", "orpheus", "playai", "distil", "qwen")
        modelos_texto = [
            m.id for m in client.models.list().data
            if not any(palabra in m.id.lower() for palabra in excluidos)
        ]
        modelos_ordenados = sorted(modelos_texto, key=lambda x: 0 if "llama" in x.lower() else 1)

        respuesta_ia = None
        ultimo_error = None
        for modelo_actual in modelos_ordenados:
            try:
                chat_completion = client.chat.completions.create(
                    messages=mensajes_enviar,
                    model=modelo_actual,
                    temperature=0.3,
                    max_tokens=500,
                )
                respuesta_ia = chat_completion.choices[0].message.content
                break
            except Exception as err_modelo:
                ultimo_error = err_modelo
                continue

        if respuesta_ia is None:
            raise ultimo_error

        historial_chat.append({"role": "assistant", "content": respuesta_ia})
        return {"respuesta": respuesta_ia}
    except Exception as e:
        print("ERROR EN GROQ:", e)
        return {"respuesta": "El asistente está procesando un alto volumen de consultas. Por favor intenta de nuevo en 15 segundos."}