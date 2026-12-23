"""Central configuration, paths, colour palette, and STATS19 code mappings."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "collisions.csv"

MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
METRICS_DIR = OUTPUTS_DIR / "metrics"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

CLEANED_PARQUET_PATH = REPORTS_DIR / "collisions_cleaned.parquet"
BEST_REGRESSION_MODEL_PATH = MODELS_DIR / "best_regression_model.joblib"
REGRESSION_PREPROCESSOR_PATH = MODELS_DIR / "regression_preprocessor.joblib"
BEST_CLASSIFICATION_MODEL_PATH = MODELS_DIR / "best_classification_model.joblib"
CLASSIFICATION_PREPROCESSOR_PATH = MODELS_DIR / "classification_preprocessor.joblib"
BEST_CLUSTERING_MODEL_PATH = MODELS_DIR / "best_clustering_model.joblib"
CLUSTERING_PREPROCESSOR_PATH = MODELS_DIR / "clustering_preprocessor.joblib"
UNIFIED_MODEL_METRICS_PATH = MODELS_DIR / "model_metrics.json"
REGRESSION_MODEL_PATH = BEST_REGRESSION_MODEL_PATH
SEVERITY_MODEL_PATH = BEST_CLASSIFICATION_MODEL_PATH
CLUSTERING_MODEL_PATH = BEST_CLUSTERING_MODEL_PATH
PREPROCESSING_OBJECTS_PATH = MODELS_DIR / "preprocessing_objects.pkl"

APP_NAME = "SAFEROAD"
APP_TITLE = "SafeRoad – Road Safety Intelligence Platform"
APP_TAGLINE = "Intelligence for Safer Roads."
APP_SUBTITLE = "Road Accident Severity and Safety Analytics"
APP_VERSION = "1.0.0"
DISCLAIMER = (
    "Historical Data Analytics – Not Real-Time Crash Prediction. "
    "SafeRoad analyses historical UK road collision records (STATS19) and does not "
    "predict the exact time or location of future accidents, guarantee future accident "
    "hotspots, or provide emergency-response predictions."
)

# Design System Colour Palette
COLORS = {
    "navy": "#0B1220",
    "dark_blue": "#14243A",
    "royal_blue": "#2563EB",
    "teal": "#14B8A6",
    "cyan": "#38BDF8",
    "orange": "#F59E0B",
    "red": "#EF4444",
    "slate": "#64748B",
    "light_bg": "#F4F7FB",
    "white": "#FFFFFF",
    "border": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
}

SEVERITY_COLORS = {
    "Fatal": "#EF4444",
    "Serious": "#F59E0B",
    "Slight": "#14B8A6",
}

# Team member configuration (placeholders — edit directly to add student names)
TEAM_MEMBERS = [
    {
        "role_id": "Member 1",
        "name": "[Student Name – Member 1]",
        "responsibility": "Accident Trend / Measure Prediction",
        "description": (
            "Develops, validates, and compares regression models (Linear Regression, "
            "Random Forest Regressor) to estimate monthly accident counts using "
            "chronological splits and calendar features."
        ),
    },
    {
        "role_id": "Member 2",
        "name": "[Student Name – Member 2]",
        "responsibility": "Accident Severity Classification",
        "description": (
            "Builds leakage-free supervised classifiers (Logistic Regression, Decision Tree, "
            "Random Forest) with class-imbalance handling and mandatory per-class recall "
            "and F1-score evaluation."
        ),
    },
    {
        "role_id": "Member 3",
        "name": "[Student Name – Member 3]",
        "responsibility": "Accident Pattern Clustering",
        "description": (
            "Applies unsupervised learning (K-Means and DBSCAN comparison) on geographic, "
            "road, weather, and lighting attributes to discover similar historical collision "
            "profiles with dynamic cluster naming."
        ),
    },
    {
        "role_id": "Member 4",
        "name": "[Student Name – Member 4]",
        "responsibility": "Road Safety Dashboard & Integration",
        "description": (
            "Integrates all ML pipelines, global interactive filters, dynamic insights engine, "
            "geographical visualisations, and project documentation into a unified Streamlit platform."
        ),
    },
]

# Official UK DfT STATS19 lookup dictionaries (for human-readable labels)
SEVERITY_MAP = {
    1: "Fatal",
    2: "Serious",
    3: "Slight",
}

DAY_OF_WEEK_MAP = {
    1: "Sunday",
    2: "Monday",
    3: "Tuesday",
    4: "Wednesday",
    5: "Thursday",
    6: "Friday",
    7: "Saturday",
}
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_ORDER = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

FIRST_ROAD_CLASS_MAP = {
    1: "Motorway",
    2: "A(M)",
    3: "A",
    4: "B",
    5: "C",
    6: "Unclassified",
    -1: "Unknown",
}

ROAD_TYPE_MAP = {
    1: "Roundabout",
    2: "One way street",
    3: "Dual carriageway",
    6: "Single carriageway",
    7: "Slip road",
    9: "Unknown",
    -1: "Unknown",
}

JUNCTION_DETAIL_MAP = {
    0: "Not at junction",
    13: "T or staggered junction",
    16: "Crossroads",
    17: "More than 4 arms",
    18: "Private drive / entrance",
    19: "Other junction",
    99: "Unknown (self reported)",
    -1: "Unknown / missing",
}

JUNCTION_CONTROL_MAP = {
    1: "Authorised person",
    2: "Auto traffic signal",
    3: "Stop sign",
    4: "Give way / uncontrolled",
    9: "Unknown",
    -1: "Not at junction / missing",
}

LIGHT_CONDITIONS_MAP = {
    1: "Daylight",
    4: "Darkness – lights lit",
    5: "Darkness – lights unlit",
    6: "Darkness – no lighting",
    7: "Darkness – lighting unknown",
    -1: "Unknown / missing",
}

WEATHER_CONDITIONS_MAP = {
    1: "Fine no high winds",
    2: "Raining no high winds",
    3: "Snowing no high winds",
    4: "Fine + high winds",
    5: "Raining + high winds",
    6: "Snowing + high winds",
    7: "Fog or mist",
    8: "Other",
    9: "Unknown",
    -1: "Unknown / missing",
}

ROAD_SURFACE_MAP = {
    1: "Dry",
    2: "Wet or damp",
    3: "Snow",
    4: "Frost or ice",
    5: "Flood (>3cm)",
    9: "Unknown",
    -1: "Unknown / missing",
}

URBAN_RURAL_MAP = {
    1: "Urban",
    2: "Rural",
    3: "Unallocated",
    -1: "Unknown",
}

POLICE_FORCE_MAP = {
    1: "Metropolitan Police",
    3: "Cumbria",
    4: "Lancashire",
    5: "Merseyside",
    6: "Greater Manchester",
    7: "Cheshire",
    10: "Northumbria",
    11: "Durham",
    12: "North Yorkshire",
    13: "West Yorkshire",
    14: "South Yorkshire",
    16: "Humberside",
    17: "Cleveland",
    20: "West Midlands",
    21: "Staffordshire",
    22: "West Mercia",
    23: "Warwickshire",
    30: "Derbyshire",
    31: "Nottinghamshire",
    32: "Lincolnshire",
    33: "Leicestershire",
    34: "Northamptonshire",
    35: "Cambridgeshire",
    36: "Norfolk",
    37: "Suffolk",
    40: "Bedfordshire",
    41: "Hertfordshire",
    42: "Essex",
    43: "Thames Valley",
    44: "Hampshire",
    45: "Surrey",
    46: "Kent",
    47: "Sussex",
    48: "City of London",
    50: "Devon and Cornwall",
    52: "Avon and Somerset",
    53: "Gloucestershire",
    54: "Wiltshire",
    55: "Dorset",
    60: "North Wales",
    61: "Gwent",
    62: "South Wales",
    63: "Dyfed-Powys",
    91: "Northern",
    92: "Grampian",
    93: "Tayside",
    94: "Fife",
    95: "Lothian and Borders",
    96: "Central",
    97: "Strathclyde",
    98: "Dumfries and Galloway",
    99: "Police Scotland",
}

# Columns strictly excluded from pre-outcome severity classification (leakage / post-outcome)
LEAKAGE_COLUMNS = [
    "collision_index",
    "collision_ref_no",
    "enhanced_severity_collision",
    "collision_injury_based",
    "collision_adjusted_severity_serious",
    "collision_adjusted_severity_slight",
    "number_of_casualties",
    "did_police_officer_attend_scene_of_accident",
    "number_of_vehicles",  # Post-collision count; excluded from primary pre-outcome model
]

# Human-readable column descriptions for Dataset Explorer
COLUMN_DESCRIPTIONS = {
    "collision_index": "Unique STATS19 collision identifier.",
    "collision_year": "Calendar year in which the collision occurred.",
    "collision_ref_no": "Police force collision reference number.",
    "location_easting_osgr": "Ordnance Survey National Grid easting coordinate (metres).",
    "location_northing_osgr": "Ordnance Survey National Grid northing coordinate (metres).",
    "longitude": "WGS84 longitude coordinate.",
    "latitude": "WGS84 latitude coordinate.",
    "police_force": "Police force area code reporting the collision.",
    "collision_severity": "Severity of collision (1=Fatal, 2=Serious, 3=Slight).",
    "number_of_vehicles": "Total number of vehicles involved in the collision.",
    "number_of_casualties": "Total number of casualties recorded in the collision.",
    "date": "Date of collision (DD/MM/YYYY).",
    "day_of_week": "Day of week (1=Sunday to 7=Saturday).",
    "time": "24-hour time of collision (HH:MM).",
    "local_authority_district": "Legacy district code (deprecated; largely -1 in newer records).",
    "local_authority_ons_district": "ONS Local Authority District code.",
    "local_authority_highway": "Local Highway Authority code.",
    "local_authority_highway_current": "Current Local Highway Authority code.",
    "first_road_class": "Classification of the primary road (Motorway, A(M), A, B, C, Unclassified).",
    "first_road_number": "Number assigned to the primary road.",
    "road_type": "Layout/type of road (Roundabout, Dual carriageway, Single carriageway, etc.).",
    "speed_limit": "Posted speed limit at collision location (mph).",
    "junction_detail_historic": "Legacy junction detail code (superseded from 2024).",
    "junction_detail": "Unified junction detail code (e.g. T/staggered, Crossroads).",
    "junction_control": "Type of control at junction (e.g. Auto signal, Give way).",
    "second_road_class": "Classification of secondary road at junction.",
    "second_road_number": "Number assigned to secondary road at junction.",
    "pedestrian_crossing_human_control_historic": "Legacy pedestrian crossing human control code.",
    "pedestrian_crossing_physical_facilities_historic": "Legacy pedestrian crossing physical facilities code.",
    "pedestrian_crossing": "Unified pedestrian crossing indicator.",
    "light_conditions": "Ambient lighting conditions at time of collision.",
    "weather_conditions": "Weather conditions at time of collision.",
    "road_surface_conditions": "Surface condition of the carriageway.",
    "special_conditions_at_site": "Legacy special site conditions indicator.",
    "carriageway_hazards_historic": "Legacy carriageway hazards code.",
    "carriageway_hazards": "Unified carriageway hazards indicator.",
    "urban_or_rural_area": "Urban (1) vs Rural (2) area classification.",
    "did_police_officer_attend_scene_of_accident": "Whether a police officer attended the scene.",
    "trunk_road_flag": "Whether collision occurred on a trunk road.",
    "lsoa_of_accident_location": "Lower Layer Super Output Area code (England & Wales).",
    "enhanced_severity_collision": "Enhanced injury-based severity code (POST-OUTCOME / LEAKAGE).",
    "collision_injury_based": "Flag indicating injury-based reporting (POST-OUTCOME / LEAKAGE).",
    "collision_adjusted_severity_serious": "Adjusted probability of Serious severity (POST-OUTCOME / LEAKAGE).",
    "collision_adjusted_severity_slight": "Adjusted probability of Slight severity (POST-OUTCOME / LEAKAGE).",
}


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for d in [
        DATA_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        GRAPHS_DIR,
        REPORTS_DIR,
        PREDICTIONS_DIR,
        METRICS_DIR,
        NOTEBOOKS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
