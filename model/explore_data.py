from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "synthetic_medical_triage.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATASET_PATH)

sns.set_theme(style="whitegrid")

priority_labels = {
    0: "Baja",
    1: "Media",
    2: "Alta",
    3: "Crítica",
}

df["triage_label"] = df["triage_level"].map(priority_labels)

numeric_columns = [
    "age",
    "heart_rate",
    "systolic_blood_pressure",
    "oxygen_saturation",
    "body_temperature",
    "pain_level",
    "chronic_disease_count",
    "previous_er_visits",
]

# 1. Distribución de prioridades
plt.figure(figsize=(8, 5))

order = ["Baja", "Media", "Alta", "Crítica"]

ax = sns.countplot(
    data=df,
    x="triage_label",
    order=order,
    hue="triage_label",
    palette="viridis",
    legend=False,
)

for container in ax.containers:
    ax.bar_label(container)

plt.title("Distribución de niveles de prioridad")
plt.xlabel("Prioridad")
plt.ylabel("Cantidad de registros")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_distribucion_prioridades.png", dpi=150)
plt.close()

# 2. Histogramas de variables numéricas
df[numeric_columns].hist(
    figsize=(14, 10),
    bins=30,
    edgecolor="black",
)

plt.suptitle("Distribución de variables numéricas", fontsize=16)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_histogramas.png", dpi=150)
plt.close()

# 3. Matriz de correlación
correlation = df[numeric_columns + ["triage_level"]].corr()

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
)

plt.title("Matriz de correlación")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_matriz_correlacion.png", dpi=150)
plt.close()

# 4. Forma de llegada
plt.figure(figsize=(8, 5))

ax = sns.countplot(
    data=df,
    x="arrival_mode",
    hue="arrival_mode",
    palette="Set2",
    legend=False,
)

for container in ax.containers:
    ax.bar_label(container)

plt.title("Distribución según forma de llegada")
plt.xlabel("Forma de llegada")
plt.ylabel("Cantidad")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_forma_llegada.png", dpi=150)
plt.close()

# 5. Variables numéricas por prioridad
fig, axes = plt.subplots(4, 2, figsize=(15, 20))
axes = axes.flatten()

for index, column in enumerate(numeric_columns):
    sns.boxplot(
        data=df,
        x="triage_label",
        y=column,
        order=order,
        hue="triage_label",
        palette="viridis",
        legend=False,
        ax=axes[index],
    )

    axes[index].set_title(f"{column} por prioridad")
    axes[index].set_xlabel("Prioridad")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_variables_por_prioridad.png", dpi=150)
plt.close()

print("Gráficos generados correctamente en:")
print(OUTPUT_DIR)

for image in sorted(OUTPUT_DIR.glob("*.png")):
    print(f"- {image.name}")