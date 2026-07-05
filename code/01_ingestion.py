"""
ETAPE 1 : INGESTION ET NETTOYAGE (bronze -> silver)
Projet ONISR - Accidents corporels 2024
"""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType
import time

spark = (
    SparkSession.builder
    .appName("onisr-ingestion")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

RAW = "data/raw"
SILVER = "data/silver"

# --- Schémas explicites -----------------------------------------------------
# Choix : tout lire en StringType d'abord. Les fichiers BAAC mélangent des
# codes numériques, des valeurs "N/A", des champs vides et des espaces
# parasites devant certains nombres négatifs (" -1"). Un typage direct en
# IntegerType ferait planter la lecture ou produirait des null silencieux.
# On type explicitement ensuite, colonne par colonne, après inspection.

def all_string_schema(columns):
    return StructType([StructField(c, StringType(), True) for c in columns])

schema_caracteristiques = all_string_schema(
    ["Num_Acc", "jour", "mois", "an", "hrmn", "lum", "dep", "com",
     "agg", "int", "atm", "col", "adr", "lat", "long"]
)
schema_lieux = all_string_schema(
    ["Num_Acc", "catr", "voie", "v1", "v2", "circ", "nbv", "vosp", "prof",
     "pr", "pr1", "plan", "lartpc", "larrout", "surf", "infra", "situ", "vma"]
)
schema_vehicules = all_string_schema(
    ["Num_Acc", "id_vehicule", "num_veh", "senc", "catv", "obs", "obsm",
     "choc", "manv", "motor", "occutc"]
)
schema_usagers = all_string_schema(
    ["Num_Acc", "id_usager", "id_vehicule", "num_veh", "place", "catu",
     "grav", "sexe", "an_nais", "trajet", "secu1", "secu2", "secu3",
     "locp", "actp", "etatp"]
)

CSV_OPTS = {"sep": ";", "header": "true", "encoding": "UTF-8", "quote": '"'}

# Valeurs sentinelles trouvées à l'inspection (ex: "#VALEURMULTI" dans nbv,
# quand plusieurs valeurs distinctes ont été fusionnées lors d'une correction
# de la base ; "N/A" pour les champs non applicables) : à traiter comme null
# avant tout cast numérique, sous peine de faire planter la conversion.
SENTINELS = ["N/A", "#VALEURMULTI", ""]


def read_raw(name, schema):
    df = spark.read.options(**CSV_OPTS).schema(schema).csv(f"{RAW}/{name}.csv")
    return df.select([F.trim(F.col(c)).alias(c) for c in df.columns])


def to_int(colname):
    return F.when(F.col(colname).isin(*SENTINELS), None).otherwise(F.col(colname)).cast("int")


print("=" * 70)
print("INSPECTION DES FICHIERS BRUTS")
print("=" * 70)

caracteristiques = read_raw("caracteristiques-2024", schema_caracteristiques)
lieux = read_raw("lieux-2024", schema_lieux)
vehicules = read_raw("vehicules-2024", schema_vehicules)
usagers = read_raw("usagers-2024", schema_usagers)

for name, df in [("caracteristiques", caracteristiques), ("lieux", lieux),
                  ("vehicules", vehicules), ("usagers", usagers)]:
    n = df.count()
    n_acc = df.select("Num_Acc").distinct().count()
    print(f"\n--- {name} : {n} lignes, {n_acc} Num_Acc distincts ---")
    df.show(3, truncate=40)

# -----------------------------------------------------------------------
# NETTOYAGE : caracteristiques
# -----------------------------------------------------------------------
n_caract_avant = caracteristiques.count()

caracteristiques_clean = (
    caracteristiques
    .dropDuplicates(["Num_Acc"])
    .withColumn("jour", to_int("jour"))
    .withColumn("mois", to_int("mois"))
    .withColumn("an", to_int("an"))
    .withColumn("heure", F.substring(F.col("hrmn"), 1, 2).cast("int"))
    .withColumn("lum", to_int("lum"))
    .withColumn("agg", to_int("agg"))
    .withColumn("int", to_int("int"))
    .withColumn("atm", to_int("atm"))
    .withColumn("col", to_int("col"))
    # lat/long : virgule decimale -> point, cast double. Beaucoup de "N/A" -> null
    .withColumn(
        "lat",
        F.when(F.col("lat").isin(*SENTINELS), None)
         .otherwise(F.regexp_replace("lat", ",", ".")).cast("double")
    )
    .withColumn(
        "long",
        F.when(F.col("long").isin(*SENTINELS), None)
         .otherwise(F.regexp_replace("long", ",", ".")).cast("double")
    )
    .filter(F.col("mois").between(1, 12) & F.col("jour").between(1, 31))
    .na.drop(subset=["Num_Acc", "an", "mois", "jour", "dep"])
)
n_caract_apres = caracteristiques_clean.count()

# -----------------------------------------------------------------------
# NETTOYAGE : lieux
# -----------------------------------------------------------------------
# Anomalie détectée à l'inspection : certains Num_Acc ont plusieurs lignes
# dans lieux.csv (jusqu'à 5), alors que la relation attendue est 1-1 avec
# caracteristiques. On garde la 1ère occurrence par accident (déterministe
# via un ordre stable) et on documente le nombre de lignes écartées.
n_lieux_avant = lieux.count()

w = F.row_number().over(
    __import__("pyspark.sql.window", fromlist=["Window"]).Window
    .partitionBy("Num_Acc").orderBy(F.monotonically_increasing_id())
)
lieux_clean = (
    lieux
    .withColumn("_rn", w)
    .filter(F.col("_rn") == 1)
    .drop("_rn")
    .withColumn("nbv", to_int("nbv"))
    .withColumn("vma", to_int("vma"))
    .withColumn("catr", to_int("catr"))
    .withColumn("circ", to_int("circ"))
    .withColumn("prof", to_int("prof"))
    .withColumn("plan", to_int("plan"))
    .withColumn("surf", to_int("surf"))
    .withColumn("infra", to_int("infra"))
    .withColumn("situ", to_int("situ"))
    # vma (vitesse max autorisée) : valeurs aberrantes connues du BAAC (ex: 1, 990)
    .withColumn(
        "vma",
        F.when(F.col("vma").between(10, 130), F.col("vma")).otherwise(None)
    )
)
n_lieux_apres = lieux_clean.count()

# -----------------------------------------------------------------------
# NETTOYAGE : vehicules
# -----------------------------------------------------------------------
n_vehicules_avant = vehicules.count()
vehicules_clean = (
    vehicules
    .dropDuplicates(["Num_Acc", "num_veh"])
    .withColumn("catv", to_int("catv"))
    .withColumn("obs", to_int("obs"))
    .withColumn("obsm", to_int("obsm"))
    .withColumn("choc", to_int("choc"))
    .withColumn("manv", to_int("manv"))
)
n_vehicules_apres = vehicules_clean.count()

# -----------------------------------------------------------------------
# NETTOYAGE : usagers
# -----------------------------------------------------------------------
n_usagers_avant = usagers.count()
current_year = 2024
usagers_clean = (
    usagers
    .dropDuplicates(["Num_Acc", "num_veh", "id_usager"])
    .withColumn("place", to_int("place"))
    .withColumn("catu", to_int("catu"))
    .withColumn("grav", to_int("grav"))
    .withColumn("sexe", to_int("sexe"))
    .withColumn("an_nais", to_int("an_nais"))
    .withColumn("trajet", to_int("trajet"))
    .withColumn(
        "age",
        F.when(
            F.col("an_nais").between(1900, current_year),
            current_year - F.col("an_nais")
        ).otherwise(None)
    )
    # age aberrant (>110 ans ou négatif) -> null plutôt que de fausser les moyennes
    .withColumn("age", F.when(F.col("age").between(0, 110), F.col("age")).otherwise(None))
)
n_usagers_apres = usagers_clean.count()

# -----------------------------------------------------------------------
# RESUME NETTOYAGE (pour le rapport)
# -----------------------------------------------------------------------
print("\n" + "=" * 70)
print("RESUME DU NETTOYAGE")
print("=" * 70)
resume = [
    ("caracteristiques", n_caract_avant, n_caract_apres),
    ("lieux", n_lieux_avant, n_lieux_apres),
    ("vehicules", n_vehicules_avant, n_vehicules_apres),
    ("usagers", n_usagers_avant, n_usagers_apres),
]
for nom, avant, apres in resume:
    print(f"{nom:20s} : {avant:>8d} -> {apres:>8d}  ({avant - apres} lignes écartées)")

# -----------------------------------------------------------------------
# ECRITURE SILVER (Parquet, partitionné par mois pour caracteristiques)
# -----------------------------------------------------------------------
t0 = time.time()
caracteristiques_clean.write.mode("overwrite").partitionBy("mois").parquet(f"{SILVER}/caracteristiques")
lieux_clean.write.mode("overwrite").parquet(f"{SILVER}/lieux")
vehicules_clean.write.mode("overwrite").parquet(f"{SILVER}/vehicules")
usagers_clean.write.mode("overwrite").parquet(f"{SILVER}/usagers")
t1 = time.time()
print(f"\nEcriture silver terminée en {t1 - t0:.2f}s")

with open("resume_nettoyage.txt", "w") as f:
    for nom, avant, apres in resume:
        f.write(f"{nom};{avant};{apres};{avant - apres}\n")

spark.stop()
