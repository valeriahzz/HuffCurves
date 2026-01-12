import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import glob
import os
import warnings
import matplotlib.cm as cm
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.stats import wilcoxon, mannwhitneyu
from scipy.optimize import curve_fit
from scipy.interpolate import PchipInterpolator
import itertools

plt.rcParams["font.family"] = "Times New Roman"
warnings.filterwarnings("ignore")

# Labels requested by the user
XLABEL = "Cumulative time / Total duration"
YLABEL = "Cumulative rainfall / Total depth"

# Define zones and their folder paths
zones = {
    'Center': 'estaciones/Center/',
    'South': 'estaciones/South/',
    'North': 'estaciones/North/',
    'Sierra Nevada': 'estaciones/Sierra Nevada/'
}

zone_event_curves = {}

# Process each zone
for zone_name, folder in zones.items():
    print(f"\nProcessing zone: {zone_name}")
    archivos = glob.glob(os.path.join(folder, "*.xlsx"))
    eventos_por_estacion = {}

    for archivo in archivos:
        nombre_archivo = os.path.basename(archivo)
        station_name = nombre_archivo.replace('.xlsx', '').replace('EST. ', 'Station ')

        df = pd.read_excel(archivo)
        header = 'Valor'
        if header not in df.columns:
            print(f"Column '{header}' not found in {archivo}")
            continue

        # Inicialización de columnas necesarias
        df['Duración'] = None
        df['Intensidad'] = None

        result_time = 0
        result_intensity = 0
        start_cell = None
        unique_durations = set()

        for i in range(len(df)):
            cell_value = df.at[i, header]
            next_cell_value = df.at[i + 1, header] if i + 1 < len(df) else 0

            if pd.notna(cell_value) and cell_value != 0:
                result_time += 10
                result_intensity += cell_value
                if start_cell is None:
                    start_cell = i
                if pd.isna(next_cell_value) or next_cell_value == 0:
                    end_cell = i
                    result_time /= 60
                    df.at[start_cell:end_cell, 'Duración'] = result_time
                    result_time = 0
                    result_intensity = 0
                    start_cell = None

            if next_cell_value == 0:
                unique_durations.clear()

        # Identificar eventos entre 5 y 6 horas
        eventos_5a6 = []
        i = 0
        while i < len(df):
            dur = df.at[i, 'Duración']
            if dur is not None and 5 <= dur < 6:
                start = i
                while i + 1 < len(df) and df.at[i + 1, 'Duración'] == dur:
                    i += 1
                end = i
                eventos_5a6.append((start, end))
            i += 1

        eventos_huff = []
        for start, end in eventos_5a6:
            evento_df = df.iloc[start:end+1]
            precipitacion = [0, evento_df[header].iloc[0:7].sum()]
            for h in range(2, 7):
                ini = 7 + (h - 2) * 6
                fin = ini + 6
                suma = evento_df[header].iloc[ini:fin].sum()
                precipitacion.append(suma)
            curva_masa = [0]
            for p in precipitacion[1:]:
                curva_masa.append(curva_masa[-1] + p)
            curva_masa = curva_masa[1:]
            curva_masa.insert(0, 0)
            max_acum = curva_masa[-1] if curva_masa[-1] != 0 else 1
            huff = [round(cm / max_acum, 4) for cm in curva_masa]
            eventos_huff.append(huff)

        if len(eventos_huff) > 0:
            eventos_por_estacion[station_name] = eventos_huff

    # Guardar eventos por zona
    zone_event_curves[zone_name] = eventos_por_estacion
# === HUFF POR ZONA (Curvas promedio y tablas de cuartiles) ===
horas_adim = np.array(range(7)) / 6  # Normalizado 0-1

def calcular_cuartiles(curva):
    """
    Calcula el % de lluvia acumulada en cada cuartil (25%, 50%, 75%, 100% del tiempo).
    curva: array normalizado (0-1)
    """
    resultados = []
    for q in [0.25, 0.5, 0.75, 1.0]:
        idx = np.searchsorted(horas_adim, q)
        if idx >= len(curva):
            idx = -1
        resultados.append(round(curva[idx]*100, 2))
    return resultados

for zona, estaciones in zone_event_curves.items():
    print(f"\n--- Curva de Huff para zona: {zona} ---")
    eventos_norm = []
    
    # Unir todos los eventos de todas las estaciones de esa zona
    for estacion, eventos in estaciones.items():
        for huff_event in eventos:
            huff_event = np.array(huff_event)
            if huff_event.ndim != 1 or len(huff_event) != 7:
                continue
            y_norm = (huff_event - huff_event[0]) / (huff_event[-1] - huff_event[0]) if (huff_event[-1] - huff_event[0]) != 0 else huff_event
            eventos_norm.append(y_norm)

    if len(eventos_norm) == 0:
        print(f"No hay eventos válidos en {zona}")
        continue

    # Promedio de los eventos de la zona
    curva_promedio = np.mean(eventos_norm, axis=0)

    # Graficar curva de Huff de la zona
    plt.figure(figsize=(8,6))
    for ev in eventos_norm:
        plt.plot(horas_adim, ev, color="lightgray", alpha=0.5)
    plt.plot(horas_adim, curva_promedio, color="red", linewidth=2, label=f"Huff curve")
    plt.xlabel(XLABEL)
    plt.ylabel(YLABEL)
    plt.title(f"{zona}")
    plt.xlim(0,1)
    plt.ylim(0,1.05)
    plt.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"huff_{zona.replace(' ', '_')}.svg")
    plt.show()

    # Calcular cuartiles
    cuartiles = calcular_cuartiles(curva_promedio)

    # Crear tabla
    df_cuartiles = pd.DataFrame({
        "Cuartil del tiempo": ["25%", "50%", "75%", "100%"],
        "Lluvia acumulada (%)": cuartiles
    })
    print(f"Tabla de cuartiles para {zona}:")
    print(df_cuartiles.to_string(index=False))

# === GRAFICAR EVENTOS CON REGRESIÓN POLINOMIAL (0,0) a (1,1) forzados ===
horas_adim = np.array(range(7)) / 6

def constrained_poly3(x, a, b):
    # Polinomio cúbico que pasa por (0,0) y (1,1)
    # y = a*x + b*x^2 + (1 - a - b)*x^3
    return a*x + b*x**2 + (1 - a - b)*x**3

# === CLUSTERING Y SELECCIÓN DE K ÓPTIMO POR ZONA ===
horas_adim = np.array(range(7)) / 6
zonas_clusters = {}

for zona, estaciones in zone_event_curves.items():
    curvas_promedio_matriz = []
    nombres_estaciones = []
    for estacion, eventos in estaciones.items():
        eventos_norm = []
        for huff_event in eventos:
            huff_event = np.array(huff_event)
            if huff_event.ndim != 1 or len(huff_event) != 7:
                continue
            y_norm = (huff_event - huff_event[0]) / (huff_event[-1] - huff_event[0]) if (huff_event[-1] - huff_event[0]) != 0 else huff_event
            eventos_norm.append(y_norm)
        if len(eventos_norm) == 0:
            continue
        curva_promedio = np.mean(eventos_norm, axis=0)
        curvas_promedio_matriz.append(curva_promedio)
        nombres_estaciones.append(estacion)
    curvas_promedio_matriz = np.array(curvas_promedio_matriz)

    if len(curvas_promedio_matriz) < 2:
        print(f"Zona {zona}: menos de 2 curvas, se omite.")
        continue

    # --- MÉTODO DEL CODO Y SILUETA ---
    K_range = range(2, min(7, len(curvas_promedio_matriz)))
    inertias = []
    silhouettes = []
    for k in K_range:
        if k >= len(curvas_promedio_matriz):
            continue
        kmeans = KMeans(n_clusters=k, random_state=42)
        labels = kmeans.fit_predict(curvas_promedio_matriz)
        inertias.append(kmeans.inertia_)
        if len(set(labels)) > 1:
            silhouettes.append(silhouette_score(curvas_promedio_matriz, labels))
        else:
            silhouettes.append(-1)

    # --- Codo: mayor cambio de pendiente ---
    diffs = np.diff(inertias)
    if len(diffs) > 0:
        i_codo = np.argmax(np.abs(diffs))
        k_codo = K_range[i_codo]
    else:
        k_codo = K_range[0]

    # --- Selección automática de k por silueta ---
    valid_silhouettes = [s for s in silhouettes if s > -1]
    if valid_silhouettes:
        max_sil = max(valid_silhouettes)
        k_candidates = [k for k, s in zip(K_range, silhouettes) if s == max_sil]
        k_sil = max(k_candidates)
    else:
        k_sil = 2

    # --- Elige el k óptimo final (puedes cambiar el criterio aquí) ---
    k_final = max(k_codo, k_sil)
    print(f"Zona {zona}: k_codo={k_codo}, k_sil={k_sil}, k_final={k_final}")

    # --- KMEANS CON K FINAL ---
    kmeans = KMeans(n_clusters=k_final, random_state=42)
    labels = kmeans.fit_predict(curvas_promedio_matriz)

    # Graficar clusters y promedios
    plt.figure(figsize=(9, 7))
    colores = cm.get_cmap('tab10', k_final)
    clusters_curvas = []
    for cluster_id in range(k_final):
        indices = np.where(labels == cluster_id)[0]
        '''
        for idx in indices:
            plt.plot(horas_adim, curvas_promedio_matriz[idx], color=colores(cluster_id), alpha=0.5,label=f'{nombres_estaciones[idx]} (Cluster {cluster_id})' if idx == indices[0] else "")
         '''   #....ACA LE AGREGUE EL COMENTARIO PARA QUE NO SALGA LA LEYENDA de las estaciones
        curva_cluster = np.mean(curvas_promedio_matriz[indices], axis=0)
        clusters_curvas.append(curva_cluster)
        plt.plot(horas_adim, curva_cluster, color=colores(cluster_id), linewidth=3, linestyle='--',
                 label=f'Cluster {cluster_id}')
    zonas_clusters[zona] = clusters_curvas

    plt.title(f"{zona} area (k={k_final})")
    plt.xlabel(XLABEL)
    plt.ylabel(YLABEL)
    plt.xlim(0, 1) 
    plt.ylim(0, 1.05)
    plt.xticks(np.arange(0, 1.01, 0.1))
    plt.yticks(np.arange(0, 1.01, 0.1))
    plt.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.legend(fontsize=8, loc='best') #....ACA LE AGREGUE EL COMENTARIO PARA QUE NO SALGA LA LEYENDA
    plt.tight_layout()
    plt.savefig(f"clusters_promedio_{zona.replace(' ', '_')}.svg")
    plt.show()

# ==============================================================
# === COMPARACIÓN ESTADÍSTICA GLOBAL ENTRE TODOS LOS CLUSTERS ===
# ==============================================================

print("\n=== COMPARACIONES ESTADÍSTICAS ENTRE TODOS LOS CLUSTERS DE TODAS LAS ZONAS ===")

# Recolectar todos los clusters de todas las zonas
todos_clusters = []
nombres_clusters = []

for zona, curvas in zonas_clusters.items():
    for i, curva in enumerate(curvas):
        todos_clusters.append(curva)
        nombres_clusters.append(f"{zona} - Cluster {i}")

# Comparar cada par de clusters (todos contra todos)
for i in range(len(todos_clusters)):
    for j in range(i + 1, len(todos_clusters)):
        c1 = todos_clusters[i]
        c2 = todos_clusters[j]
        nombre1 = nombres_clusters[i]
        nombre2 = nombres_clusters[j]

        # --- Mann-Whitney U test ---
        stat_mw, p_mw = mannwhitneyu(c1, c2, alternative='two-sided')

        # --- Wilcoxon test ---
        if len(c1) == len(c2):
            stat_wil, p_wil = wilcoxon(c1, c2)
            interpretacion = "DIFERENTES" if p_wil < 0.05 else "SIMILARES"
            print(f"{nombre1} vs {nombre2} | "
                  f"Wilcoxon → stat={stat_wil:.4f}, p={p_wil:.4f} | "
                  f"Mann-Whitney → stat={stat_mw:.4f}, p={p_mw:.4f} | "
                  f"→ {interpretacion}")
        else:
            interpretacion = "DIFERENTES" if p_mw < 0.05 else "SIMILARES"
            print(f"{nombre1} vs {nombre2} | "
                  f"Mann-Whitney → stat={stat_mw:.4f}, p={p_mw:.4f} "
                  f"(Wilcoxon no aplica) | → {interpretacion}")

# --- AGRUPACIÓN VISUAL DE CURVAS ---
# Gráfica 1: Clúster 1 SN - clúster 0 Norte - clúster 1 Centro - clúster 0 Sur
curvas_g1 = []
labels_g1 = []
if "Sierra Nevada" in zonas_clusters and len(zonas_clusters["Sierra Nevada"]) > 1:
    curvas_g1.append(zonas_clusters["Sierra Nevada"][1])
    labels_g1.append("SN Cl1")
if "North" in zonas_clusters and len(zonas_clusters["North"]) > 0:
    curvas_g1.append(zonas_clusters["North"][0])
    labels_g1.append("North Cl0")
if "Center" in zonas_clusters and len(zonas_clusters["Center"]) > 1:
    curvas_g1.append(zonas_clusters["Center"][1])
    labels_g1.append("Center Cl1")
if "South" in zonas_clusters and len(zonas_clusters["South"]) > 0:
    curvas_g1.append(zonas_clusters["South"][0])
    labels_g1.append("Sur Cl0")
if curvas_g1:
    nueva_g1 = np.mean(curvas_g1, axis=0)
else:
    nueva_g1 = np.array([0]*7)

# --- GRAFICAR Y ANALIZAR G1 ---
plt.figure(figsize=(8, 6))
for curva, label in zip(curvas_g1, labels_g1):
    plt.plot(horas_adim, curva, label=label)
plt.plot(horas_adim, nueva_g1, color='black', linewidth=3, linestyle='--', label='Promedio G1')

plt.xlabel(XLABEL)
plt.ylabel(YLABEL)
plt.tight_layout()
# plt.savefig("grafica1_grupo_visual.svg")
# plt.show()

# Gráfica 2: Clúster 2 SN - clúster 1 Norte - clúster 0 Centro
curvas_g2 = []
labels_g2 = []
if "Sierra Nevada" in zonas_clusters and len(zonas_clusters["Sierra Nevada"]) > 2:
    curvas_g2.append(zonas_clusters["Sierra Nevada"][2])
    labels_g2.append("SN Cl2")
if "Norte" in zonas_clusters and len(zonas_clusters["Norte"]) > 1:
    curvas_g2.append(zonas_clusters["Norte"][1])
    labels_g2.append("Norte Cl1")
if "Centro" in zonas_clusters and len(zonas_clusters["Centro"]) > 0:
    curvas_g2.append(zonas_clusters["Centro"][0])
    labels_g2.append("Centro Cl0")
if curvas_g2:
    nueva_g2 = np.mean(curvas_g2, axis=0)
else:
    nueva_g2 = np.array([0]*7)

plt.figure(figsize=(8, 6))
for curva, label in zip(curvas_g2, labels_g2):
    plt.plot(horas_adim, curva, label=label)
plt.plot(horas_adim, nueva_g2, color='black', linewidth=3, linestyle='--', label='Promedio G2')
plt.xlabel(XLABEL)
plt.ylabel(YLABEL)
plt.tight_layout()
# plt.savefig("grafica2_grupo_visual.svg")
# plt.show()

# Gráfica 3: Clúster 0 SN y clúster 1 de Sur
curvas_g3 = []
labels_g3 = []
if "Sierra Nevada" in zonas_clusters and len(zonas_clusters["Sierra Nevada"]) > 0:
    curvas_g3.append(zonas_clusters["Sierra Nevada"][0])
    labels_g3.append("SN Cl0")
if "Sur" in zonas_clusters and len(zonas_clusters["Sur"]) > 1:
    curvas_g3.append(zonas_clusters["Sur"][1])
    labels_g3.append("Sur Cl1")
if curvas_g3:
    nueva_g3 = np.mean(curvas_g3, axis=0)
else:
    nueva_g3 = np.array([0]*7)

plt.figure(figsize=(8, 6))
for curva, label in zip(curvas_g3, labels_g3):
    plt.plot(horas_adim, curva, label=label)
plt.plot(horas_adim, nueva_g3, color='black', linewidth=3, linestyle='--', label='Promedio G3')

plt.xlabel(XLABEL)
plt.ylabel(YLABEL)
plt.tight_layout()
# plt.savefig("grafica3_grupo_visual.svg")
# plt.show()

# --- ANÁLISIS ESTADÍSTICO ENTRE LAS NUEVAS CURVAS ---
curvas_nuevas = [nueva_g1, nueva_g2, nueva_g3]
labels_nuevas = ["Nueva G1", "Nueva G2", "Nueva G3"]

# print("\nComparaciones estadísticas entre las nuevas curvas promedio:")
for i in range(len(curvas_nuevas)):
    for j in range(i+1, len(curvas_nuevas)):
        c1, c2 = curvas_nuevas[i], curvas_nuevas[j]
        stat_mw, p_mw = mannwhitneyu(c1, c2, alternative='two-sided')
        if len(c1) == len(c2):
            stat_wil, p_wil = wilcoxon(c1, c2)
            print(f"{labels_nuevas[i]} vs {labels_nuevas[j]} | Wilcoxon: stat={stat_wil:.4f}, p={p_wil:.4f} | Mann-Whitney: stat={stat_mw:.4f}, p={p_mw:.4f}")
        else:
            print(f"{labels_nuevas[i]} vs {labels_nuevas[j]} | Mann-Whitney: stat={stat_mw:.4f}, p={p_mw:.4f} (Wilcoxon no aplica)")

# --- GRAFICAR LAS 3 NUEVAS CURVAS JUNTAS ---
plt.figure(figsize=(8, 6))
plt.plot(horas_adim, nueva_g1, label='Nueva G1', linewidth=2)
plt.plot(horas_adim, nueva_g2, label='Nueva G2', linewidth=2)
plt.plot(horas_adim, nueva_g3, label='Nueva G3', linewidth=2)
plt.xlabel(XLABEL)
plt.ylabel(YLABEL)
#plt.legend()....ACA LE AGREGUE EL COMENTARIO PARA QUE NO SALGA LA LEYENDA
plt.tight_layout()
# plt.savefig("grafica4_tres_nuevas_curvas.svg")
# plt.show()

# --- CREAR LA NUEVA GRÁFICA SOLICITADA POR EL USUARIO ---
# Unir Nueva G1 y Nueva G2 (promedio) y compararla con Nueva G3
curva_promedio_12 = (nueva_g1 + nueva_g2) / 2

plt.figure(figsize=(8, 6))
plt.plot(horas_adim, curva_promedio_12, label='Curve 1', linewidth=2)
plt.plot(horas_adim, nueva_g3, label='Curve 2', linewidth=2)
plt.xlabel(XLABEL)
plt.ylabel(YLABEL)
plt.xlim(0, 1)
plt.ylim(0, 1.05)
plt.xticks(np.arange(0, 1.01, 0.1))
plt.yticks(np.arange(0, 1.01, 0.1))
plt.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.7)
plt.legend() 
plt.tight_layout()
plt.savefig('grafica_nueva_curva1_vs_curva2.svg')
plt.show()


def suavizar_curva(x, y):
    try:
        params, _ = curve_fit(constrained_poly3, x, y, bounds=([-10, -10], [10, 10]))
        return constrained_poly3(x, *params)
    except Exception as e:
        print("Warning: curve_fit falló:", e)
        coeffs = np.polyfit(x, y, 3)
        return np.polyval(coeffs, x)


# --- SUAVIZADO CON PCHIP Y GRAFICAR ---
def suavizar_pchip(x, y, n_points=200):
    x_new = np.linspace(x.min(), x.max(), n_points)
    pchip = PchipInterpolator(x, y)
    y_suav = pchip(x_new)
    y_suav = np.clip(y_suav, 0, 1.05)
    return x_new, y_suav

def graficar_suavizadas_pchip(x, curvas, labels, titulo, filename, colors=None):
    plt.figure(figsize=(8, 6))
    for i, (y, label) in enumerate(zip(curvas, labels)):
        x_suav, y_suav = suavizar_pchip(x, y)
        color = None
        if colors and i < len(colors):
            color = colors[i]
        plt.plot(x_suav, y_suav, '-', linewidth=2, label=label, color=color)
    plt.xlabel(XLABEL)
    plt.ylabel(YLABEL)
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.xticks(np.arange(0, 1.01, 0.1))
    plt.yticks(np.arange(0, 1.01, 0.1))
    plt.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

x = np.asarray(horas_adim, dtype=float)

# Gráfica 1
graficar_suavizadas_pchip(x, curvas_g1 + [nueva_g1], labels_g1 + ['Promedio G1'], "Gráfica 1: SN Cl1, Norte Cl0, Centro Cl1, Sur Cl0 (suavizadas)", "grafica1_grupo_visual_suavizada.svg")

# Gráfica 2
graficar_suavizadas_pchip(x, curvas_g2 + [nueva_g2], labels_g2 + ['Promedio G2'], "Gráfica 2: SN Cl2, Norte Cl1, Centro Cl0 (suavizadas)", "grafica2_grupo_visual_suavizada.svg")

# Gráfica 3
graficar_suavizadas_pchip(x, curvas_g3 + [nueva_g3], labels_g3 + ['Promedio G3'], "Gráfica 3: SN Cl0, Sur Cl1 (suavizadas)", "grafica3_grupo_visual_suavizada.svg")

# Gráfica 4 (las tres nuevas curvas juntas)
graficar_suavizadas_pchip(x, [nueva_g1, nueva_g2, nueva_g3], ["Nueva G1", "Nueva G2", "Nueva G3"], "Gráfica 4: Las 3 nuevas curvas promedio (suavizadas)", "grafica4_tres_nuevas_curvas_suavizadas.svg")

# Curva 1 vs Curva 2 (promedio G1+G2 vs G3)
graficar_suavizadas_pchip(
    x,
    [curva_promedio_12, nueva_g3],
    ["Curve 1", "Curve 2"],
    "",
    "grafica_nueva_curva1_vs_curva2_suavizada.svg",
    colors=['blue', 'red']
)

# Curva final (promedio de Curva 1 y Curva 2)
curva_final = (curva_promedio_12 + nueva_g3) / 2
graficar_suavizadas_pchip(x, [curva_final], ["Curva Final"], "Curva Final: Promedio Curva 1 y Curva 2 (suavizada)", "grafica_curva_final_suavizada.svg")

# --- ANÁLISIS ESTADÍSTICO ENTRE LA CURVA PROMEDIO (Curva 1) Y Nueva G3 (Curva 2) ---
print("\n=== ANÁLISIS ESTADÍSTICO ENTRE CURVA 1 Y CURVA 2 ===")

try:
    # Prueba de Mann-Whitney (no requiere tamaños iguales)
    stat_mw, p_mw = mannwhitneyu(curva_promedio_12, nueva_g3, alternative='two-sided')
    print(f"Mann-Whitney U test → estadístico = {stat_mw:.4f}, p-valor = {p_mw:.4f}")

    # Prueba de Wilcoxon (solo si ambas curvas tienen igual longitud)
    if len(curva_promedio_12) == len(nueva_g3):
        stat_wil, p_wil = wilcoxon(curva_promedio_12, nueva_g3)
        print(f"Wilcoxon test → estadístico = {stat_wil:.4f}, p-valor = {p_wil:.4f}")
    else:
        print("Wilcoxon test → no aplica (las curvas tienen diferente tamaño).")

except Exception as e:
    print(f"Error al realizar las pruebas estadísticas: {e}")

# --- CALCULAR PORCENTAJES ACUMULADOS EN CADA CUARTIL PARA CURVA 1 Y CURVA 2 ---
def calcular_cuartiles(curva, nombre):
    """
    Calcula el porcentaje acumulado de lluvia para cada 25 % de la duración total.
    curva: lista o array con valores normalizados [0..1]
    """
    # Cuartiles de duración (0.25, 0.5, 0.75, 1.0)
    duraciones = [0.25, 0.5, 0.75, 1.0]
    horas_norm = np.linspace(0, 1, len(curva))
    resultados = []

    for d in duraciones:
        # Buscar el valor acumulado más cercano al tiempo indicado
        idx = np.searchsorted(horas_norm, d)
        if idx >= len(curva):
            idx = -1
        lluvia_acum = curva[idx] * 100  # Convertir a porcentaje
        resultados.append(round(lluvia_acum, 2))
    
    df = pd.DataFrame({
        "Cuartil del tiempo": ["25 %", "50 %", "75 %", "100 %"],
        "Lluvia acumulada (%)": resultados
    })
    print(f"\nTabla de cuartiles para {nombre}:")
    print(df.to_string(index=False))
    return df

# Aplicar a Curva 1 y Curva 2
df_cuartiles_1 = calcular_cuartiles(curva_promedio_12, "Curva 1 (Promedio G1+G2)")
df_cuartiles_2 = calcular_cuartiles(nueva_g3, "Curva 2 (G3)")

# Combinar ambas en una sola tabla comparativa
df_comparacion = pd.DataFrame({
    "Cuartil del tiempo": ["25 %", "50 %", "75 %", "100 %"],
    "Curva 1 - Lluvia acumulada (%)": df_cuartiles_1["Lluvia acumulada (%)"],
    "Curva 2 - Lluvia acumulada (%)": df_cuartiles_2["Lluvia acumulada (%)"]
})

print("\n=== Tabla comparativa de porcentajes acumulados por cuartil ===")
print(df_comparacion.to_string(index=False))

