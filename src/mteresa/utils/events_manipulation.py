import pandas as pd

def _require(df, columns, why):
    """Fails early, with a clear error message."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing columns ({why}): {missing}. "
            f"Available columns: {list(df.columns)}"
        )

def filter_events(
    df: pd.DataFrame,
    events_to_keep: str | list[str] | None = None,
    event_column: str = "event_alias",
) -> pd.DataFrame:
    """Filter a DataFrame to include only rows with specified event names.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to filter.
    events_to_keep : str | list[str] | None, default None
        A single event string or a list of event strings to retain.
        event_column : str, default 'event_alias'
        The column name containing event names.

    Returns
    -------
    pd.DataFrame
        A filtered copy of the original DataFrame.

    Raises
    ------
    ValueError
        If `events_to_keep` is None.
    KeyError
        If `event_column` is not present in `df.columns`.
    """
    if events_to_keep is None:
        raise ValueError(
            "`events_to_keep` must be specified. Pass a single event string or a"
            " list of event strings."
        )

    if event_column not in df.columns:
        raise KeyError(
        f"Column '{event_column}' not found in DataFrame. Available columns:"
        f" {list(df.columns)}"
        )

    if isinstance(events_to_keep, str):
        events_to_keep = [events_to_keep]

    return df[df[event_column].isin(events_to_keep)].copy()

def timestamp_to_irt(df, 
                     timestamp_column = 'timestamp',
                     session_column = 'session_id',
                     event_alias_column = 'event_alias',
                     filter_events=None):

    """Transform timestamp into IRT. Aggregate by sessions and events"""

    df = df.copy()

    _require(df, [timestamp_column, session_column, event_alias_column], 'always necessary')

    if filter_events is not None:
            if isinstance(filter_events, str):
                filter_events = [filter_events]

            df = df[df[event_alias_column].isin(filter_events)].copy()
            if df.empty:
                raise ValueError(f"Events in filter not found: {filter_events}")

    df = df.sort_values([session_column, timestamp_column])

    df['irt'] = (
        df
        .groupby([session_column, event_alias_column])[timestamp_column]
        .diff()
    )
    return df.dropna(subset=['irt'])

if __name__ == '__main__':
    df = pd.read_csv('sandbox\\sofia_teste_csv.csv')
    df = timestamp_to_irt(df)
    print(df[df['event_alias'] == 'right effective nose poke'])