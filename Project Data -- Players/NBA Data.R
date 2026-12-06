require(nbastatR)
require(tidyr)
require(dplyr)
require(devtools)
library(hoopR)
library(purrr)
library(arrow)
Sys.setenv("VROOM_CONNECTION_SIZE" = 131072 * 2)

## NBA PLAYER DATA

base_url <- paste0(
  "https://github.com/sportsdataverse/sportsdataverse-data/",
  "releases/download/nba_stats_leaguedash/"
)

# Download and read a Parquet file
get_nba_player_stats <- function(table, season) {
  
  filename <- paste0(
    "player_stats_", table, "_", season, ".parquet"
  )
  
  url <- paste0(base_url, filename)
  
  download.file(
    url,
    destfile = filename,
    mode = "wb",
    method = "libcurl"
  )
  
  read_parquet(filename)
}


seasons <- 2017:2026

tables <- c("base", "advanced", "scoring", "usage")

# Store tables from last 10 years
nba_stats <- list()

for (season in seasons) {
  
  nba_stats[[as.character(season)]] <- list()
  
  for (table in tables) {
    
    nba_stats[[as.character(season)]][[table]] <-
      get_nba_player_stats(table, season)
    
  }
}


# Put tables from nba_stats list together

base_stats <- bind_rows(
  lapply(nba_stats, `[[`, "base")
)

adv_stats <- bind_rows(
  lapply(nba_stats, `[[`, "advanced")
)

scoring_stats <- bind_rows(
  lapply(nba_stats, `[[`, "scoring")
)

usage_stats <- bind_rows(
  lapply(nba_stats, `[[`, "usage")
)


# Download Data
base_stats_NBA_players <- write.csv(base_stats, 
                                    "base_stats_NBA_players.csv", 
                                    row.names = FALSE)


adv_stats_NBA_players <- write.csv(adv_stats, 
                                    "adv_stats_NBA_players.csv", 
                                    row.names = FALSE)

scoring_stats_NBA_players <- write.csv(scoring_stats, 
                                    "scoring_stats_NBA_players.csv", 
                                    row.names = FALSE)

usage_stats_NBA_players <- write.csv(usage_stats, 
                                    "usage_stats_NBA_players.csv", 
                                    row.names = FALSE)







## NBA TEAM DATA

base_url <- paste0(
  "https://github.com/sportsdataverse/sportsdataverse-data/",
  "releases/download/nba_stats_leaguedash/"
)

# Download and read a team Parquet file
get_nba_team_stats <- function(table, season) {
  
  filename <- paste0("team_stats_", table, "_", season, ".parquet")
  
  download.file(
    paste0(base_url, filename),
    destfile = filename,
    mode = "wb",
    method = "libcurl"
  )
  
  read_parquet(filename)
}

seasons <- 2017:2026

team_tables <- c("base", "advanced", "scoring", "fourfactors", "opponent")
# also available: "misc", "defense"

# Store team tables from last 10 years
nba_team_stats <- list()

for (season in seasons) {
  
  nba_team_stats[[as.character(season)]] <- list()
  
  for (table in team_tables) {
    nba_team_stats[[as.character(season)]][[table]] <-
      get_nba_team_stats(table, season)
  }
}

# Combine each table across seasons
base_team_stats        <- bind_rows(lapply(nba_team_stats, `[[`, "base"))
adv_team_stats         <- bind_rows(lapply(nba_team_stats, `[[`, "advanced"))
scoring_team_stats     <- bind_rows(lapply(nba_team_stats, `[[`, "scoring"))
fourfactors_team_stats <- bind_rows(lapply(nba_team_stats, `[[`, "fourfactors"))
opponent_team_stats    <- bind_rows(lapply(nba_team_stats, `[[`, "opponent"))

# Save to CSV
write.csv(base_team_stats,        "base_stats_NBA_teams.csv",        row.names = FALSE)
write.csv(adv_team_stats,         "adv_stats_NBA_teams.csv",         row.names = FALSE)
write.csv(scoring_team_stats,     "scoring_stats_NBA_teams.csv",     row.names = FALSE)
write.csv(fourfactors_team_stats, "fourfactors_stats_NBA_teams.csv", row.names = FALSE)
write.csv(opponent_team_stats,    "opponent_stats_NBA_teams.csv",    row.names = FALSE)


box_url <- paste0(
  "https://github.com/sportsdataverse/sportsdataverse-data/",
  "releases/download/espn_nba_player_boxscores/"
)

get_player_box <- function(season) {
  filename <- paste0("player_box_", season, ".parquet")
  download.file(paste0(box_url, filename), destfile = filename,
                mode = "wb", method = "libcurl")
  read_parquet(filename)
}

seasons <- 2017:2026

player_box <- bind_rows(lapply(seasons, get_player_box))

# One row per starter per game
starters <- player_box %>%
  filter(starter == TRUE) %>%
  select(season, season_type, game_id, game_date, team_id, team_abbreviation,
         home_away, opponent_team_abbreviation, team_winner,
         athlete_id, athlete_display_name, athlete_position_abbreviation)

# One row per team per game, with the five starters in one column
starting_lineups <- starters %>%
  arrange(game_id, team_id, athlete_display_name) %>%
  group_by(season, season_type, game_id, game_date, team_id, team_abbreviation,
           home_away, opponent_team_abbreviation, team_winner) %>%
  summarise(starting_lineup = paste(athlete_display_name, collapse = ", "),
            .groups = "drop")

write.csv(starters,         "starters_NBA_games.csv",         row.names = FALSE)
write.csv(starting_lineups, "starting_lineups_NBA_teams.csv", row.names = FALSE)


