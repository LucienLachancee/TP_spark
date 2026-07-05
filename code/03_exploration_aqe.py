"""
EXPLORATION AU-DELA DU COURS : AQE et nombre de partitions de shuffle
Projet ONISR - Accidents corporels 2024

Protocole :
- Une seule opération fixe : jointure usagers x caracteristiques puis
  agrégation groupBy(dep, mois) -- une vraie étape de shuffle.
- Un seul réglage qui varie à chaque run : (AQE on/off, shuffle.partitions).
- Nouvelle SparkSession à chaque run pour isoler la mesure (pas de cache
  résiduel, pas d'AQE "réchauffé" par un run précédent).
- 3 configurations :
    A. AQE désactivé, shuffle.partitions = 200 (valeur par défaut Spark)
    B. AQE désactivé, shuffle.partitions = 8   (ajusté à la taille réelle)
    C. AQE activé,    shuffle.partitions = 200 (AQE recoalesce après coup)
"""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import time

SILVER = "data/silver"

CONFIGS = [
    ("A_AQE_off_200part", False, 200),
    ("B_AQE_off_8part", False, 8),
    ("C_AQE_on_200part", True, 200),
]

resultats = []

for nom, aqe_enabled, shuffle_parts in CONFIGS:
    spark = (
        SparkSession.builder
        .appName(f"onisr-aqe-{nom}")
        .master("local[*]")
        .config("spark.sql.adaptive.enabled", str(aqe_enabled).lower())
        .config("spark.sql.shuffle.partitions", str(shuffle_parts))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    caracteristiques = spark.read.parquet(f"{SILVER}/caracteristiques").select("Num_Acc", "dep", "mois")
    usagers = spark.read.parquet(f"{SILVER}/usagers").select("Num_Acc", "grav")

    df = (
        usagers.join(caracteristiques, "Num_Acc")
        .groupBy("dep", "mois")
        .agg(F.count("*").alias("nb"), F.avg("grav").alias("grav_moy"))
    )

    t0 = time.time()
    n_partitions_finales = df.rdd.getNumPartitions()
    n = df.count()
    t1 = time.time()

    duree = t1 - t0
    print(f"[{nom}] AQE={aqe_enabled}  shuffle.partitions={shuffle_parts}  "
          f"-> {duree:.3f}s  ({n} lignes résultat, {n_partitions_finales} partitions "
          f"déclarées avant exécution)")

    resultats.append((nom, aqe_enabled, shuffle_parts, duree, n))
    spark.stop()

print("\n" + "=" * 70)
print("RESUME (à reporter dans le rapport)")
print("=" * 70)
print(f"{'Config':22s} {'AQE':6s} {'shuffle.part':13s} {'temps (s)':10s}")
for nom, aqe, sp, d, n in resultats:
    print(f"{nom:22s} {str(aqe):6s} {sp:<13d} {d:.3f}")

with open("resume_nettoyage.txt", "w") as f:
    f.write("config;aqe;shuffle_partitions;duree_s;nb_lignes\n")
    for nom, aqe, sp, d, n in resultats:
        f.write(f"{nom};{aqe};{sp};{d:.4f};{n}\n")
