import pandas as pd

def _require(df, columns, why):
    """Fails early, with a clear error message."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing columns ({why}): {missing}. "
            f"Available columns: {list(df.columns)}"
        )

def timestamp_to_irt(df, 
                     operant_event_alias, 
                     timestamp_column = 'timestamp',
                     session_column = 'session_id', 
                     separate_events=True):
    """Transform timestamp into IRT. Aggregate by sessions"""
    _require(df, [timestamp_column, session_column], 'always necessary')
    if isinstance(timestamp_column, str):
        timestamp_column = [timestamp_column]

    df = df.sort_values([session_column, timestamp_column])
    df['timestamp_idx'] = df.index + 1
    
    if separate_events:
        df['irt'] = df.groupby(session_column)[timestamp_column].diff()

    return df.dropna(subset=['irt']).copy()

if __name__ == '__main__':
    df = pd.read_csv('sandbox\\sofia_teste_csv.csv')
    print(timestamp_to_irt(df))

