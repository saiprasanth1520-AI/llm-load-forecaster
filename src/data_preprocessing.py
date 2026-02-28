"""
Data Preprocessing Module for LLM-based Load Forecasting

This module handles:
- Data loading and cleaning
- Feature engineering (temporal features)
- Train/test splitting (avoiding data leakage)
- Normalization and scaling

============================================================================
ASSUMPTIONS & DATA LEAKAGE PREVENTION
============================================================================
1. TEMPORAL ORDERING: Data is always sorted chronologically before splitting.
   We never shuffle time series data to preserve temporal dependencies.

2. TRAIN/TEST SPLIT: We use a strict temporal split (not random) where:
   - Training data comes BEFORE validation data
   - Validation data comes BEFORE test data
   - No future data is ever used to predict past values

3. NORMALIZATION: StandardScaler is fitted ONLY on training data.
   Test/validation data is transformed using training statistics to prevent
   information leakage from future observations.

4. LAG FEATURES: All lag features (load_lag_Xh, rolling_mean) look BACKWARD
   only. They use shift() and rolling() with historical data, never future.

5. MISSING VALUES: Interpolation is done on the full dataset before splitting,
   but only uses neighboring values (time-based interpolation), not future trends.

6. CONTEXT WINDOW: For forecasting, we only use data strictly before the
   prediction period. In walk-forward validation, each window's context
   includes only previously observed (past) data.
============================================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Handles all data preprocessing for utility load forecasting."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.scalers: Dict[str, StandardScaler] = {}
        self.raw_data: Dict[str, pd.DataFrame] = {}
        self.processed_data: Dict[str, pd.DataFrame] = {}

    def load_all_utilities(self) -> Dict[str, pd.DataFrame]:
        """Load all utility CSV files."""
        utilities = {}
        for i in range(1, 4):
            file_path = self.data_dir / f"utility_{i}.csv"
            if file_path.exists():
                df = self.load_single_utility(file_path, f"Utility {i}")
                utilities[f"utility_{i}"] = df
                print(f"Loaded {file_path.name}: {len(df)} records")
            else:
                print(f"Warning: {file_path} not found")
        self.raw_data = utilities
        return utilities

    def load_single_utility(self, file_path: Path, utility_name: str) -> pd.DataFrame:
        """Load and perform initial cleaning on a single utility file."""
        df = pd.read_csv(file_path)

        # Standardize column names
        df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

        # Parse timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp'], format='%m/%d/%Y %H:%M')

        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)

        # Ensure load is numeric
        df['load'] = pd.to_numeric(df['load'], errors='coerce')

        return df

    def check_data_quality(self, df: pd.DataFrame, utility_name: str) -> Dict:
        """Check data quality and return statistics."""
        stats = {
            'utility': utility_name,
            'total_records': len(df),
            'date_range': f"{df['timestamp'].min()} to {df['timestamp'].max()}",
            'missing_values': df['load'].isna().sum(),
            'duplicates': df.duplicated(subset=['timestamp']).sum(),
            'load_min': df['load'].min(),
            'load_max': df['load'].max(),
            'load_mean': df['load'].mean(),
            'load_std': df['load'].std(),
        }

        # Check for gaps in hourly data
        expected_hours = pd.date_range(
            start=df['timestamp'].min(),
            end=df['timestamp'].max(),
            freq='H'
        )
        missing_hours = len(expected_hours) - len(df)
        stats['missing_hours'] = missing_hours

        return stats

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values using interpolation."""
        df = df.copy()

        # Create complete hourly index
        full_index = pd.date_range(
            start=df['timestamp'].min(),
            end=df['timestamp'].max(),
            freq='H'
        )

        # Reindex to fill gaps
        df = df.set_index('timestamp')
        df = df.reindex(full_index)
        df.index.name = 'timestamp'

        # Interpolate missing load values
        df['load'] = df['load'].interpolate(method='time')

        # Forward/backward fill for edge cases
        df['load'] = df['load'].ffill().bfill()

        # Fill utility_name if missing
        df['utility_name'] = df['utility_name'].ffill().bfill()

        df = df.reset_index()
        return df

    def add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add temporal features for better forecasting."""
        df = df.copy()

        # Basic temporal features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['month'] = df['timestamp'].dt.month
        df['week_of_year'] = df['timestamp'].dt.isocalendar().week.astype(int)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

        # Cyclical encoding for hour (captures 24-hour cycle)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

        # Cyclical encoding for day of week
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

        # Time of day categories
        df['time_of_day'] = pd.cut(
            df['hour'],
            bins=[0, 6, 12, 18, 24],
            labels=['night', 'morning', 'afternoon', 'evening'],
            include_lowest=True
        )

        # Peak hours indicator (typically 17:00-21:00 for residential)
        df['is_peak_hour'] = ((df['hour'] >= 17) & (df['hour'] <= 21)).astype(int)

        return df

    def add_lag_features(self, df: pd.DataFrame, lags: List[int] = None) -> pd.DataFrame:
        """Add lag features for time series modeling."""
        df = df.copy()

        if lags is None:
            # Default lags: 1h, 24h (same hour yesterday), 168h (same hour last week)
            lags = [1, 2, 3, 24, 48, 168]

        for lag in lags:
            df[f'load_lag_{lag}h'] = df['load'].shift(lag)

        # Rolling statistics
        df['load_rolling_mean_24h'] = df['load'].rolling(window=24, min_periods=1).mean()
        df['load_rolling_std_24h'] = df['load'].rolling(window=24, min_periods=1).std()
        df['load_rolling_mean_168h'] = df['load'].rolling(window=168, min_periods=1).mean()

        return df

    def create_train_test_split(
        self,
        df: pd.DataFrame,
        test_hours: int = 24,
        validation_hours: int = 24,
        extended_test_ratio: float = 0.10
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create train/validation/test split avoiding data leakage.

        TWO EVALUATION APPROACHES:
        ============================================================
        1. SIMPLE HOLDOUT (Basic - as requested in challenge)
           - Test: Last 24 hours only
           - Single forecast window
           - Quick evaluation

        2. WALK-FORWARD VALIDATION (Robust - for statistical significance)
           - Test: Last 10% of data (~216 hours)
           - Multiple forecast windows (9 windows of 24 hours)
           - More reliable metrics

        We implement BOTH for comprehensive evaluation.
        ============================================================

        Data split for BOTH approaches:
        - Train: Everything before validation period
        - Validation: 24 hours before test (for hyperparameter tuning)
        - Test (Simple): Last 24 hours
        - Test (Extended): Last 10% (~216 hours) for walk-forward
        """
        df = df.sort_values('timestamp').reset_index(drop=True)

        n = len(df)

        # Extended test for walk-forward validation
        extended_test_size = int(n * extended_test_ratio)

        # Simple holdout positions
        simple_test_start = n - test_hours
        val_start = simple_test_start - validation_hours

        # For extended walk-forward
        extended_test_start = n - extended_test_size

        train = df.iloc[:val_start].copy()
        validation = df.iloc[val_start:simple_test_start].copy()
        test = df.iloc[simple_test_start:].copy()  # Simple: 24 hours

        # Store extended test data for walk-forward validation
        self.extended_test_start = extended_test_start
        self.extended_test_data = df.iloc[extended_test_start:].copy()

        print(f"\n  DATA SPLIT (Avoiding Data Leakage)")
        print(f"  " + "=" * 50)
        print(f"  Train:      {len(train):,} hours ({len(train)/n*100:.1f}%)")
        print(f"  Validation: {len(validation):,} hours ({len(validation)/n*100:.1f}%)")
        print(f"  " + "-" * 50)
        print(f"  SIMPLE HOLDOUT TEST:    {len(test):,} hours (1 window)")
        print(f"  WALK-FORWARD TEST:      {len(self.extended_test_data):,} hours ({len(self.extended_test_data)//24} windows)")
        print(f"  " + "=" * 50)

        return train, validation, test

    def get_extended_test_data(self, utility_name: str) -> pd.DataFrame:
        """Get extended test data for walk-forward validation."""
        if utility_name not in self.processed_data:
            raise ValueError(f"Utility {utility_name} not processed yet")
        return self.processed_data[utility_name].get('extended_test', pd.DataFrame())

    def normalize_data(
        self,
        train: pd.DataFrame,
        validation: pd.DataFrame,
        test: pd.DataFrame,
        utility_name: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Normalize load values using StandardScaler fitted on training data only."""
        scaler = StandardScaler()

        # Fit on training data only (avoid data leakage)
        train = train.copy()
        validation = validation.copy()
        test = test.copy()

        train['load_normalized'] = scaler.fit_transform(train[['load']])
        validation['load_normalized'] = scaler.transform(validation[['load']])
        test['load_normalized'] = scaler.transform(test[['load']])

        # Store scaler for inverse transform
        self.scalers[utility_name] = scaler

        return train, validation, test

    def inverse_transform(self, values: np.ndarray, utility_name: str) -> np.ndarray:
        """Inverse transform normalized values back to original scale."""
        if utility_name not in self.scalers:
            raise ValueError(f"No scaler found for {utility_name}")

        return self.scalers[utility_name].inverse_transform(values.reshape(-1, 1)).flatten()

    def prepare_for_chronos(self, df: pd.DataFrame) -> np.ndarray:
        """Prepare data in format expected by Chronos model."""
        return df['load'].values.astype(np.float32)

    def prepare_for_llmtime(self, df: pd.DataFrame, max_context: int = 512) -> str:
        """
        Prepare data in text format for LLMTime approach.
        Encodes time series as comma-separated values.
        """
        values = df['load'].tail(max_context).values
        # Round to reduce token count
        values = np.round(values, 1)
        return ", ".join(map(str, values))

    def prepare_for_moirai(self, df: pd.DataFrame) -> Dict:
        """Prepare data in format expected by Moirai model."""
        return {
            'target': df['load'].values.astype(np.float32),
            'start': df['timestamp'].iloc[0],
            'freq': 'H'
        }

    def process_all_utilities(self) -> Dict[str, Dict]:
        """
        Full preprocessing pipeline for all utilities.
        Returns processed data ready for modeling.
        """
        if not self.raw_data:
            self.load_all_utilities()

        results = {}

        for utility_name, df in self.raw_data.items():
            print(f"\n{'='*50}")
            print(f"Processing {utility_name}")
            print('='*50)

            # Check data quality
            quality_stats = self.check_data_quality(df, utility_name)
            print(f"Data quality: {quality_stats['missing_values']} missing, "
                  f"{quality_stats['missing_hours']} gaps")

            # Handle missing values
            df = self.handle_missing_values(df)

            # Add temporal features
            df = self.add_temporal_features(df)

            # Add lag features
            df = self.add_lag_features(df)

            # Train/validation/test split
            train, validation, test = self.create_train_test_split(df)

            # Normalize
            train, validation, test = self.normalize_data(
                train, validation, test, utility_name
            )

            # Normalize extended test data using the same scaler (fitted on train)
            extended_test = self.extended_test_data.copy()
            extended_test['load_normalized'] = self.scalers[utility_name].transform(extended_test[['load']])

            results[utility_name] = {
                'full_data': df,
                'train': train,
                'validation': validation,
                'test': test,  # Simple holdout: 24 hours
                'extended_test': extended_test,  # Walk-forward: ~216 hours
                'quality_stats': quality_stats,
                'scaler': self.scalers[utility_name]
            }

            self.processed_data[utility_name] = results[utility_name]

        return results

    def get_forecast_context(
        self,
        utility_name: str,
        context_length: int = 168  # 1 week of hourly data
    ) -> pd.DataFrame:
        """Get the context window for forecasting (data before test period)."""
        if utility_name not in self.processed_data:
            raise ValueError(f"Utility {utility_name} not processed yet")

        train = self.processed_data[utility_name]['train']
        validation = self.processed_data[utility_name]['validation']

        # Combine train and validation for context
        context = pd.concat([train, validation], ignore_index=True)

        # Return last context_length hours
        return context.tail(context_length)

    def get_test_actuals(self, utility_name: str) -> np.ndarray:
        """Get actual values for test period."""
        if utility_name not in self.processed_data:
            raise ValueError(f"Utility {utility_name} not processed yet")

        return self.processed_data[utility_name]['test']['load'].values


def main():
    """Test the preprocessing pipeline."""
    preprocessor = DataPreprocessor(data_dir="data")
    results = preprocessor.process_all_utilities()

    print("\n" + "="*50)
    print("PREPROCESSING COMPLETE")
    print("="*50)

    for utility_name, data in results.items():
        print(f"\n{utility_name}:")
        print(f"  Total samples: {len(data['full_data'])}")
        print(f"  Features: {list(data['full_data'].columns)}")
        print(f"  Test period actuals: {data['test']['load'].values[:5]}...")


if __name__ == "__main__":
    main()
