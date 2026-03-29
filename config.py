import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW = os.path.join(PROJECT_DIR, "data", "raw")
DATA_PROCESSED = os.path.join(PROJECT_DIR, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
LOGS_DIR = os.path.join(PROJECT_DIR, "logs")
SCHEDULE_FILE = os.path.join(PROJECT_DIR, "schedule", "ipl2026.csv")
DISCORD_SCRIPT = "/Users/adibos/Workspace/send_discord.sh"

CRICSHEET_URL = "https://cricsheet.org/downloads/ipl_male_csv2.zip"
CRICSHEET_ZIP = os.path.join(DATA_RAW, "ipl_male_csv2.zip")

# Team name normalization: Cricsheet full name -> abbreviation
TEAM_ABBREV = {
    "Chennai Super Kings": "CSK",
    "Delhi Capitals": "DC",
    "Delhi Daredevils": "DC",
    "Gujarat Titans": "GT",
    "Kolkata Knight Riders": "KKR",
    "Lucknow Super Giants": "LSG",
    "Mumbai Indians": "MI",
    "Punjab Kings": "PBKS",
    "Kings XI Punjab": "PBKS",
    "Rajasthan Royals": "RR",
    "Royal Challengers Bengaluru": "RCB",
    "Royal Challengers Bangalore": "RCB",
    "Sunrisers Hyderabad": "SRH",
    "Rising Pune Supergiant": "RPS",
    "Rising Pune Supergiants": "RPS",
    "Gujarat Lions": "GL",
    "Pune Warriors": "PW",
    "Kochi Tuskers Kerala": "KTK",
    "Deccan Chargers": "DCH",
}

# Home venues per team (primary home grounds)
HOME_VENUES = {
    "Chennai Super Kings": ["MA Chidambaram Stadium"],
    "Delhi Capitals": ["Arun Jaitley Stadium", "Feroz Shah Kotla"],
    "Gujarat Titans": ["Narendra Modi Stadium"],
    "Kolkata Knight Riders": ["Eden Gardens"],
    "Lucknow Super Giants": ["Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium", "Ekana Cricket Stadium"],
    "Mumbai Indians": ["Wankhede Stadium"],
    "Punjab Kings": ["Punjab Cricket Association IS Bindra Stadium", "Maharaja Yadavindra Singh International Cricket Stadium"],
    "Rajasthan Royals": ["Sawai Mansingh Stadium", "Barsapara Cricket Stadium"],
    "Royal Challengers Bengaluru": ["M Chinnaswamy Stadium"],
    "Royal Challengers Bangalore": ["M Chinnaswamy Stadium"],
    "Sunrisers Hyderabad": ["Rajiv Gandhi International Stadium"],
}

# Canonical team names (map old names to current)
TEAM_CANONICAL = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiant": "Rising Pune Supergiant",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Deccan Chargers": "Deccan Chargers",
    "Gujarat Lions": "Gujarat Lions",
    "Pune Warriors": "Pune Warriors",
    "Kochi Tuskers Kerala": "Kochi Tuskers Kerala",
}

SEASONS_CUTOFF = 2011
FORM_WINDOW = 5
RETRAIN_EVERY_N_MATCHES = 10
