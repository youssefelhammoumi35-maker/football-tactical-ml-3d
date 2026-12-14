export interface SeasonInfo {
  Season: number;
  Season_Label: string;
}

export interface RoleSummary {
  cluster_id: number;
  order: number;
  name: string;
  short: string;
  line: string;
  color: string;
  description: string;
  count: number;
  share_pct: number;
  hybrid_pct: number;
  mean_purity_pct: number;
  top_pos_fbref?: Record<string, number>;
  top_strengths_z?: Record<string, number>;
  top_weaknesses_z?: Record<string, number>;
  radar_z?: Record<string, number>;
  pitch_pos?: { x: number; z: number };
}

export interface TeamStyleSummary {
  style_id: number;
  order: number;
  name: string;
  short: string;
  color: string;
  description: string;
  count: number;
  share_pct: number;
  mean_possession: number;
  mean_verticalite: number;
  mean_pressing_haut: number;
  mean_npxg_p90: number;
  exemplars: string[];
  top_overrepresented_roles?: Record<string, number>;
}

export interface SimulatorSlider {
  key: string;
  label: string;
  group: string;
  step: number;
  min: number;
  max: number;
  median: number;
}

export interface OverviewResponse {
  kpis: {
    n_players: number;
    n_teams: number;
    n_seasons: number;
    n_tactical_features: number;
    pca_components: number;
    pca_variance_pct: number;
    pca_3d_variance_pct: number;
    n_roles: number;
    n_hybrids: number;
    hybrid_pct: number;
    cv_best_model: string;
    cv_accuracy_pct: number;
    cv_pure_accuracy_pct: number;
    n_team_styles: number;
    ecosystem_rows: number;
    tm_match_rate_pct: number;
  };
  seasons: SeasonInfo[];
  comps: string[];
  squads: string[];
  roles: RoleSummary[];
  styles: TeamStyleSummary[];
  radar_labels: string[];
  simulator_sliders: SimulatorSlider[];
  simulator_presets: Record<string, Record<string, number>>;
}

export interface MethodologyResponse {
  audit: {
    n_rows_raw: number;
    n_cols_raw: number;
    duplicates_raw: number;
    n_rows_after_min_filter: number;
    goalkeepers_excluded: number;
    n_players_final: number;
    n_tactical_features: number;
    outliers_winsorized_cells: number;
    max_pairwise_abs_corr: number;
    missing_pct_before_imputation: Record<string, number>;
    team_indices_check?: {
      ligue1_1920_pressing_mean: number;
    };
  };
  seasons: Array<{
    season: number;
    season_label: string;
    n_players: number;
    n_teams: number;
    is_out_of_time: boolean;
  }>;
  leagues: Array<{ comp: string; n_players: number }>;
  pillars: Array<{
    name: string;
    features: Array<{ key: string; label: string }>;
  }>;
  n_players_total: number;
  n_teams_total: number;
  transfermarkt?: {
    transfermarkt_sources: {
      players_total: number;
      valuations_total: number;
      clubs_total: number;
      combined_rows_ecosystem: number;
    };
    matching_quality: {
      match_rate_pct: number;
      matched_players_seasons: number;
      n_fbref_players_seasons: number;
    };
  };
}

export interface PlayerRecord {
  idx: number;
  player: string;
  squad: string;
  comp: string;
  season: number;
  season_label: string;
  age: number | null;
  pos: string;
  min: number;
  cluster_id: number;
  role_short: string;
  role_name: string;
  role_color: string;
  prob_principal: number;
  role_secondaire: string;
  prob_secondaire: number;
  entropy: number;
  is_hybrid: boolean;
  pc1: number;
  pc2: number;
  pc3: number;
  npxg: number;
  xag: number;
  sca: number;
  prgp: number;
  market_value_m: number | null;
  foot: string;
  height_cm: number | null;
  tm_sub_pos: string;
}

export interface PlayersListResponse {
  total_matched: number;
  returned: number;
  players: PlayerRecord[];
}

export interface RoleProbItem {
  cluster_id: number;
  role_name: string;
  role_short: string;
  color: string;
  prob_pct: number;
}

export interface SimilarPlayerItem {
  player_idx: number;
  player: string;
  squad: string;
  season_label: string;
  pos_fbref: string;
  role_short: string;
  similarity_pct: number;
}

export interface PlayerDetailResponse {
  idx: number;
  player: string;
  nation: string;
  squad: string;
  comp: string;
  season: number;
  season_label: string;
  age: number | null;
  pos: string;
  min: number;
  gls: number;
  ast: number;
  market_value_m: number | null;
  foot: string;
  height_cm: number | null;
  tm_sub_pos: string;
  contract_expiration: string;
  cluster_id: number;
  role_name: string;
  role_short: string;
  role_color: string;
  role_description: string;
  prob_principal: number;
  role_secondaire: string;
  prob_secondaire: number;
  entropy: number;
  is_hybrid: boolean;
  pc1: number;
  pc2: number;
  pc3: number;
  stats?: Array<{ key: string; label: string; value: number | null }>;
  probabilities: RoleProbItem[];
  radar: { labels: string[]; keys: string[]; z_values: number[]; raw_values: number[] };
  similar_players: SimilarPlayerItem[];
  history: Array<{
    idx: number;
    season_label: string;
    squad: string;
    role_short: string;
    prob_principal: number;
    is_hybrid: boolean;
  }>;
}

export interface PredictRoleResponse {
  cluster_id: number;
  role_name: string;
  role_short: string;
  role_color: string;
  role_description: string;
  macro_position: string;
  prob_principal: number;
  role_secondaire: string;
  role_secondaire_short: string;
  prob_secondaire: number;
  entropy: number;
  is_hybrid: boolean;
  model_votes: Array<{
    model: string;
    role_short: string;
    confidence_pct: number;
    cv_metric: string;
    is_winner: boolean;
  }>;
  pc1: number;
  pc2: number;
  pc3: number;
  stats?: Array<{ key: string; label: string; value: number | null }>;
  probabilities: RoleProbItem[];
  radar: { labels: string[]; z_values: number[] };
  similar_players: SimilarPlayerItem[];
}

export interface CompareResponse {
  player_a: PlayerDetailResponse;
  player_b: PlayerDetailResponse;
  deltas: Array<{
    label: string;
    a_raw: number;
    b_raw: number;
    a_z: number;
    b_z: number;
    diff_z: number;
  }>;
}

export interface TeamRecord {
  squad: string;
  comp: string;
  season: number;
  season_label: string;
  style_id: number;
  style_name: string;
  style_short: string;
  style_color: string;
  possession: number;
  verticalite: number;
  pressing_haut: number;
  possession_100: number;
  verticalite_100: number;
  pressing_haut_100: number;
  npxg_p90: number;
  n_players: number;
}

export interface TeamTrajectoryResponse {
  squad: string;
  seasons: Array<{
    season: number;
    season_label: string;
    comp: string;
    style_id: number;
    style_short: string;
    style_color: string;
    possession: number;
    verticalite: number;
    pressing_haut: number;
  }>;
}

export interface TeamDetailResponse {
  squad: string;
  comp: string;
  season: number;
  season_label: string;
  n_players: number;
  style_id: number;
  style_name: string;
  style_short: string;
  style_color: string;
  style_description: string;
  possession: number;
  verticalite: number;
  pressing_haut: number;
  possession_100: number;
  verticalite_100: number;
  pressing_haut_100: number;
  stats: Array<{ key: string; label: string; value: number }>;
  key_players: Array<{ idx: number; player: string; role_short: string; min: number; age: number | null }>;
  available_seasons: Array<{ season: number; season_label: string; style_short: string }>;
}

export interface ShapDriver {
  feature: string;
  label: string;
  shap_value: number;
  impact_pct: number;
}

export interface ScoutingRecommendation {
  rank: number;
  player_idx: number;
  player: string;
  squad: string;
  comp: string;
  season: number;
  season_label: string;
  age: number | null;
  pos_fbref: string;
  minutes: number;
  role_principal: string;
  role_short: string;
  role_secondaire: string;
  prob_target_role_pct: number;
  is_hybrid: boolean;
  tactical_fit_score: number;
  style_fit_score: number;
  role_fit_score: number;
  dna_fit_score: number;
  logreg_style_score: number;
  moneyball_score: number;
  market_value_m: number | null;
  foot: string;
  height_cm: number | null;
  tm_sub_pos: string;
  radar: { labels: string[]; keys: string[]; z_values: number[]; raw_values: number[] };
  shap_explanation: {
    top_positive: ShapDriver[];
    top_negative: ShapDriver[];
  };
}

export interface ScoutingResponse {
  team: {
    squad: string;
    comp: string;
    season: number;
    season_label: string;
    style_id: number;
    style_name: string;
    style_short: string;
    possession_100: number;
    verticalite_100: number;
    pressing_haut_100: number;
  };
  target_role_id: number | null;
  target_role: string;
  prototype_radar_z: number[] | null;
  candidates_evaluated: number;
  recommendations: ScoutingRecommendation[];
  moneyball_scatter: Array<{
    player: string;
    squad: string;
    age: number | null;
    fit: number;
    mv: number;
    moneyball: number;
    foot: string;
  }>;
  algorithm_used: string;
  sort_mode: string;
}

export interface GlobalSearchResponse {
  query: string;
  players: Array<{
    idx: number;
    player: string;
    squad: string;
    season: number;
    season_label: string;
    role_short: string;
    role_color: string;
    is_hybrid: boolean;
    market_value_m: number | null;
  }>;
  teams: Array<{
    squad: string;
    comp: string;
    season: number;
    season_label: string;
    style_short: string;
    style_color: string;
  }>;
}

export interface MetricsResponse {
  pca: {
    n_components_selected: number;
    selection_criteria: {
      kaiser_lambda_gt_1: number;
      horn_parallel_analysis_95pct: number;
      selected_cum_variance_pct: number;
      pc1_pc3_cum_variance_pct: number;
    };
    spectrum_top15: Array<{
      pc: string;
      eigenvalue: number;
      horn_95pct: number;
      variance_pct: number;
      cum_variance_pct: number;
    }>;
    loadings: Record<
      string,
      {
        variance_pct: number;
        eigenvalue: number;
        interpretation: string;
        top_positive: Array<{ feature: string; label_fr: string; loading: number }>;
        top_negative: Array<{ feature: string; label_fr: string; loading: number }>;
      }
    >;
  };
  clustering: {
    selected_model: {
      algorithm: string;
      covariance_type: string;
      k_opt: number;
      bic: number;
      silhouette: number;
      davies_bouldin: number;
      calinski_harabasz: number;
      n_hybrids: number;
      hybrid_pct: number;
    };
    ari_at_k9: Record<string, number>;
    gmm_grid: Array<{
      covariance_type: string;
      k: number;
      bic: number;
      aic: number;
      silhouette: number;
      davies_bouldin: number;
      calinski_harabasz: number;
      hybrid_pct: number;
    }>;
    algorithm_benchmark: Array<{
      algorithm: string;
      k: number;
      silhouette: number;
      davies_bouldin: number;
      calinski_harabasz: number;
    }>;
    roles: RoleSummary[];
    top_hybrid_pairs: Record<string, number>;
  };
  validation: {
    best_model: string;
    cv_benchmark: Array<{
      model: string;
      accuracy_mean: number;
      accuracy_std: number;
      f1_macro_mean: number;
      kappa_mean: number;
      log_loss_mean: number;
      accuracy_pure_players: number;
      accuracy_hybrid_players: number;
      train_time_sec: number;
    }>;
    confusion_matrix_ordered_labels: string[];
    confusion_matrix_norm_pct: number[][];
    feature_importance: Array<{
      feature: string;
      label_fr: string;
      pillar: string;
      perm_importance: number;
      rf_importance: number;
    }>;
    pillar_importance_share_pct: Record<string, number>;
  };
  team_styles: {
    k_opt: number;
    best_algorithm: string;
    algorithm_benchmark: Array<{
      algorithm: string;
      k: number;
      silhouette: number;
      davies_bouldin: number;
      calinski_harabasz: number;
      stability_ari: number;
      composite_score: number;
    }>;
    kmeans_grid: Array<{
      k: number;
      inertia: number;
      silhouette: number;
      davies_bouldin: number;
      calinski_harabasz: number;
    }>;
    role_lift_by_style: Record<string, Record<string, number>>;
    styles: TeamStyleSummary[];
  };
  tactical_fit: {
    best_algorithm: string;
    benchmark: Array<{
      algorithm: string;
      short_name: string;
      family: string;
      roc_auc: number;
      precision_at_10: number;
      ndcg_at_10: number;
      separation_gap_sigma: number;
      time_sec: number;
    }>;
  };
  optimizations?: {
    version: string;
    calibration_and_parity: {
      method: string;
      optimal_temperature: number;
      log_loss_reduction_pct: number;
      hgb_raw: { accuracy_pct: number; log_loss: number; brier_score: number };
      hgb_calibrated: { accuracy_pct: number; log_loss: number; brier_score: number };
      logreg_winsorized_parity: { accuracy_pct: number; log_loss: number; brier_score: number };
    };
    empirical_bayes_shrinkage: {
      historical_hybrid_rate_pct: number;
      raw_2526_hybrid_rate_pct: number;
      recommended_m0_minutes: number;
      stabilized_2526_hybrid_rate_pct: number;
    };
    padj_defensive_stats: {
      mean_abs_corr_raw: number;
      mean_abs_corr_padj: number;
      bias_reduction_pct: number;
      features: Array<{
        feature: string;
        label: string;
        corr_with_possession_raw: number;
        corr_with_possession_padj: number;
      }>;
    };
    tactical_fit_optimization: {
      optimal_weights: {
        cv_best_roc_auc: number;
        cv_best_ndcg_at_10: number;
      };
      temporal_transfer_backtest: {
        n_real_transfers_evaluated: number;
        mean_fit_actual_new_club_pct: number;
        random_style_baseline_pct: number;
        lift_vs_random_x: number;
        mean_fit_high_minutes_1800plus_pct: number;
        mean_fit_lower_minutes_pct: number;
      };
    };
  };
  feature_labels_fr: Record<string, string>;
}
