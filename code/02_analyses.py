"""
ETAPE 2 : ANALYSES ET OPTIMISATION (silver -> gold)
Projet ONISR - Accidents corporels 2024
"""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import Window
import time

spark = (
    SparkSession.builder
    .appName("onisr-analyses")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

SILVER = "data/silver"
GOLD = "data/gold"

caracteristiques = spark.read.parquet(f"{SILVER}/caracteristiques")
lieux = spark.read.parquet(f"{SILVER}/lieux")
vehicules = spark.read.parquet(f"{SILVER}/vehicules")
usagers = spark.read.parquet(f"{SILVER}/usagers")

# Libellés des codes météo (atm) du dictionnaire BAAC, pour un rapport lisible
LIBELLES_ATM = {
    1: "Normale", 2: "Pluie légère", 3: "Pluie forte", 4: "Neige - grêle",
    5: "Brouillard - fumée", 6: "Vent fort - tempête", 7: "Temps éblouissant",
    8: "Temps couvert", 9: "Autre",
}
atm_mapping = F.create_map([F.lit(x) for pair in LIBELLES_ATM.items() for x in pair])

# Libellés de gravité (grav)
LIBELLES_GRAV = {1: "Indemne", 2: "Tué", 3: "Blessé hospitalisé", 4: "Blessé léger"}
grav_mapping = F.create_map([F.lit(x) for pair in LIBELLES_GRAV.items() for x in pair])


# =============================================================================
# ANALYSE 1 : AGREGATION -- gravité des accidents selon la météo
# =============================================================================
print("=" * 70)
print("ANALYSE 1 (agrégation) : gravité par condition météo")
print("=" * 70)

usagers_grav = usagers.filter(F.col("grav").isNotNull())

analyse_meteo = (
    caracteristiques
    .join(usagers_grav, "Num_Acc")
    .groupBy("atm")
    .agg(
        F.count("*").alias("nb_usagers"),
        F.sum(F.when(F.col("grav") == 2, 1).otherwise(0)).alias("nb_tues"),
        F.round(F.avg(F.when(F.col("grav") == 2, 1).otherwise(0)) * 100, 2).alias("pct_tues"),
    )
    .withColumn("libelle_meteo", atm_mapping[F.col("atm")])
    .orderBy(F.desc("nb_usagers"))
)
analyse_meteo.show(20, truncate=False)

# Lecture métier : condition la plus fréquente = temps normal (volume d'exposition
# le plus élevé) ; regarder pct_tues permet de relativiser par le nombre de cas.


# =============================================================================
# ANALYSE 2 : JOINTURE -- profil des victimes selon le type de route et la vitesse
# =============================================================================
print("=" * 70)
print("ANALYSE 2 (jointure) : gravité selon type de route et vitesse autorisée")
print("=" * 70)

LIBELLES_CATR = {
    1: "Autoroute", 2: "Route nationale", 3: "Route départementale",
    4: "Voie communale", 5: "Hors réseau public", 6: "Parc de stationnement",
    7: "Route de métropole urbaine", 9: "Autre",
}
catr_mapping = F.create_map([F.lit(x) for pair in LIBELLES_CATR.items() for x in pair])

analyse_route = (
    caracteristiques.select("Num_Acc")
    .join(lieux.select("Num_Acc", "catr", "vma"), "Num_Acc")
    .join(usagers_grav.select("Num_Acc", "grav"), "Num_Acc")
    .groupBy("catr")
    .agg(
        F.count("*").alias("nb_usagers"),
        F.round(F.avg("vma"), 1).alias("vma_moyenne"),
        F.round(F.avg(F.when(F.col("grav") == 2, 1).otherwise(0)) * 100, 2).alias("pct_tues"),
    )
    .withColumn("libelle_route", catr_mapping[F.col("catr")])
    .orderBy(F.desc("nb_usagers"))
)
analyse_route.show(20, truncate=False)

# Lecture métier : la vitesse autorisée moyenne suit logiquement le type de
# voie ; comparer pct_tues entre autoroute et route départementale illustre
# l'effet de la vitesse sur la gravité malgré un trafic plus dense sur voies rapides.


# =============================================================================
# ANALYSE 3 : WINDOW FUNCTION -- classement des départements par accidentalité
# =============================================================================
print("=" * 70)
print("ANALYSE 3 (window) : classement des départements")
print("=" * 70)

w_dep = Window.orderBy(F.desc("nb_accidents"))
w_dep_mois = Window.partitionBy("dep").orderBy(F.desc("nb_accidents_mois"))

classement_dep = (
    caracteristiques
    .groupBy("dep")
    .agg(F.count("*").alias("nb_accidents"))
    .withColumn("rang_national", F.rank().over(w_dep))
    .orderBy("rang_national")
)
classement_dep.show(15)

# Variante : mois le plus accidentogène par département (window partitionnée)
dep_mois = (
    caracteristiques
    .groupBy("dep", "mois")
    .agg(F.count("*").alias("nb_accidents_mois"))
    .withColumn("rang_mois", F.rank().over(w_dep_mois))
    .filter(F.col("rang_mois") == 1)
)
print("\nMois le plus accidentogène par département (top 10 département par volume) :")
dep_mois.join(classement_dep, "dep").orderBy("rang_national").select(
    "dep", "rang_national", "mois", "nb_accidents_mois"
).show(10)

# Lecture métier : le rang national identifie les départements à cibler en
# priorité (souvent corrélé à la population/au trafic) ; le mois-pic par
# département permet de moduler les campagnes de prévention dans le temps.


# =============================================================================
# OPTIMISATION MESUREE : broadcast join sur lieux (petite table)
# =============================================================================
print("=" * 70)
print("OPTIMISATION : broadcast join caracteristiques x lieux")
print("=" * 70)

caracteristiques.cache()
lieux.cache()
caracteristiques.count()
lieux.count()

# Par défaut, Spark broadcast déjà automatiquement toute table sous
# spark.sql.autoBroadcastJoinThreshold (10 Mo). La table lieux (silver,
# ~54k lignes) passe sous ce seuil : sans intervention, le plan est déjà
# un BroadcastHashJoin. Pour mesurer un vrai contraste, on désactive
# temporairement l'auto-broadcast afin de forcer un SortMergeJoin (shuffle),
# puis on compare avec le hint broadcast() explicite.

spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")

t0 = time.time()
n1 = caracteristiques.join(lieux, "Num_Acc").count()
t1 = time.time()
print(f"Jointure SANS broadcast (shuffle forcé) : {t1 - t0:.3f}s  ({n1} lignes)")
print("--- Plan (SortMergeJoin attendu) ---")
caracteristiques.join(lieux, "Num_Acc").explain()

t2 = time.time()
n2 = caracteristiques.join(F.broadcast(lieux), "Num_Acc").count()
t3 = time.time()
print(f"Jointure AVEC broadcast()               : {t3 - t2:.3f}s  ({n2} lignes)")
print("--- Plan (BroadcastHashJoin attendu) ---")
caracteristiques.join(F.broadcast(lieux), "Num_Acc").explain()

# Restaurer le comportement par défaut pour la suite du pipeline
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "10485760")

with open("resume_nettoyage.txt", "w") as f:
    f.write(f"sans_broadcast_s;{t1 - t0:.4f}\n")
    f.write(f"avec_broadcast_s;{t3 - t2:.4f}\n")


# =============================================================================
# ECRITURE GOLD
# =============================================================================
analyse_meteo.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{GOLD}/analyse_meteo")
analyse_route.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{GOLD}/analyse_route")
classement_dep.coalesce(1).write.mode("overwrite").option("header", "true").csv(f"{GOLD}/classement_departements")

print("\nEcriture gold terminée.")
input("\n>>> Spark UI disponible sur http://localhost:4040 -- appuie sur Entrée pour terminer <<<\n")

spark.stop()
