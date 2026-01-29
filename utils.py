import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report
from sklearn.tree import export_text
from collections import Counter
from hmm import hmm_get_activity_classification


# Function to extract activity duration data
def get_activity_duration_data(df):
    """
    Extract activity duration data from the DataFrame.

    Parameters:
    df (pandas.DataFrame): Input DataFrame.

    Returns:
    pandas.DataFrame: DataFrame with activity duration data.
    """
    # Filtering activity rows
    activities = df[df["ItemName"] == "label"]

    # Splitting value into different columns
    activities[["case", "location", "activity"]] = activities["Value"].str.split(
        ":|\\|", expand=True
    )

    # Selecting required columns
    activities = activities[["Time", "ItemName", "case", "location", "activity"]]

    # Convert time to datetime format
    activities["Time"] = pd.to_datetime(activities["Time"])

    # Filtering start and stop events
    start_events = activities[activities["case"] == "START"].reset_index(drop=True)
    stop_events = activities[activities["case"] == "STOP"].reset_index(drop=True)

    # Calculating duration in seconds
    result = (stop_events["Time"] - start_events["Time"]).dt.total_seconds()

    # Creating new DataFrame for activity duration
    activity_duration_df = pd.DataFrame(
        {
            "Start Time": start_events["Time"],
            "Stop Time": stop_events["Time"],
            "Activity": start_events["activity"],
            "Time Duration(s)": result,
        }
    )

    # Saving to CSV named "activity_duration_monitoring_data.csv"
    activity_duration_df.to_csv("activity_duration_monitoring_data.csv")

    return activity_duration_df


# Function to get unique values from a column
def unique_values_in_column(dataframe, column_name):
    """
    Get unique values from a DataFrame column.

    Parameters:
    dataframe (pandas.DataFrame): Input DataFrame.
    column_name (str): Name of the column.

    Returns:
    list: List of unique values.
    """
    unique_values = dataframe[column_name].unique().tolist()
    return unique_values


# Function to get unique values with counts
def unique_values_with_count(dataframe, column_name):
    """
    Get unique values with their counts from a DataFrame column.

    Parameters:
    dataframe (pandas.DataFrame): Input DataFrame.
    column_name (str): Name of the column.

    Returns:
    dict: Dictionary with unique values as keys and counts as values.
    """
    unique_counts = dataframe[column_name].value_counts().to_dict()
    return unique_counts


# Function to check if Series values are 0 or 1
def check_series_values(series):
    """
    Check if all values in a Series are either 0 or 1.

    Parameters:
    series (pandas.Series): Input Series.

    Returns:
    bool: True if all values are 0 or 1, False otherwise.
    """
    return series.isin([0, 1]).all()


# Custom aggregation function to get the last value
def custom_agg(column):
    """
    Custom aggregation function to get the last value in a column.

    Parameters:
    column (pandas.Series): Input Series.

    Returns:
    object: Last value in the Series.
    """
    return column.iloc[-1] if not column.empty else None


# Function to transform DataFrame to equal interval format
def transform_to_equal_interval(dataframe, frequency="1T"):
    """
    Transform DataFrame to an equal interval format.

    Parameters:
    dataframe (pandas.DataFrame): Input DataFrame.
    frequency (str): Frequency interval (default is '1T' for 1 minute).

    Returns:
    pandas.DataFrame: Transformed DataFrame.
    """
    # Convert time to datetime format
    dataframe["Time"] = pd.to_datetime(dataframe["Time"])

    # Set time as index
    dataframe.set_index("Time", inplace=True)

    # Pivot DataFrame for equal intervals
    transformed_df = dataframe.pivot_table(
        index=pd.Grouper(freq=frequency),
        columns="ItemName",
        values="Value",
        aggfunc=custom_agg,
        fill_value=None,
    )

    # Replace NaN values
    transformed_df = transformed_df.where(pd.notnull(transformed_df), None)

    return transformed_df


# Function to select specified columns
def select_columns(dataframe, column_list):
    """
    Select specified columns from a DataFrame.

    Parameters:
    dataframe (pandas.DataFrame): Input DataFrame.
    column_list (list of str): List of column names to select.

    Returns:
    pandas.DataFrame: DataFrame with selected columns.
    """
    common_columns = [col for col in dataframe.columns if col in column_list]
    return dataframe[common_columns]


# Function to remove rows starting with a specific string
def remove_rows_starting_with_string(dataframe, column_name, word):
    """
    Remove rows from a DataFrame where a specific column starts with a given word.

    Parameters:
    dataframe (pandas.DataFrame): Input DataFrame.
    column_name (str): Name of the column to check.
    word (str): The word to check for.

    Returns:
    pandas.DataFrame: DataFrame with specified rows removed.
    """
    dataframe[column_name] = dataframe[column_name].astype(str)
    filtered_dataframe = dataframe[~dataframe[column_name].str.startswith(word)]
    return filtered_dataframe


# Function to extract location and activity
def extract_location_and_activity(row):
    """
    Extract location and activity information from a given row.

    Parameters:
    row (pandas.Series): Input row.

    Returns:
    pandas.Series: Series containing extracted 'location' and 'activity' information.
    """
    if row["label"]:
        data = row["label"].split(":")[1].split("|")
        return pd.Series(data, index=["location", "activity"])


# Function to filter rows based on given values list
def filter_rows_based_on_given_values_list(df, values_list, column="ItemName"):
    """
    Filter rows in a DataFrame based on a given list of values.

    Parameters:
    df (pandas.DataFrame): Input DataFrame.
    values_list (list): List of values to filter by.
    column (str): Name of the column to filter.

    Returns:
    pandas.DataFrame: DataFrame containing filtered rows.
    """
    filtered_df = df[df[column].isin(values_list)]
    return filtered_df


# Function to calculate motion counts
def get_motion_count_from_presence_dataframe(df, frequency="1T"):
    """
    Calculate motion counts from a DataFrame containing presence data.

    Parameters:
    df (pandas.DataFrame): Input DataFrame.

    Returns:
    pandas.DataFrame: DataFrame with aggregated motion counts.
    """
    df["Time"] = pd.to_datetime(df["Time"])
    interval = "5S" if frequency == "1T" else "1T"
    presence_items = [
        "kitchen_presence",
        "bathroom_presence",
        "livingroom_presence_table",
        "bedroom_presence",
    ]
    filtered_df = filter_rows_based_on_given_values_list(df, presence_items)
    filtered_df_copy = filtered_df.copy()
    filtered_df_copy.replace({"ON": 1, "OFF": 0}, inplace=True)
    a = transform_to_equal_interval(filtered_df_copy, frequency=interval)
    df_resampled = a.resample(interval).asfreq()
    resampled_cleaned_df = df_resampled.ffill().fillna(0)
    output_df = resampled_cleaned_df.resample(frequency).sum()
    return output_df


# Function to clean and prepare sensor data
def get_cleaned_sensor_dataframe(df, frequency="1T"):
    """
    Clean and prepare sensor data.

    Parameters:
    df (pandas.DataFrame): Input DataFrame.

    Returns:
    pandas.DataFrame: Cleaned DataFrame.
    """
    df = remove_rows_starting_with_string(df.copy(), "Value", "STOP")
    df.replace({"ON": 1, "OFF": 0}, inplace=True)
    pivot_df = transform_to_equal_interval(df.copy(), frequency=frequency)
    rooms = ["kitchen", "bedroom", "bathroom", "livingroom"]
    sensors = ["CO2", "temperature", "luminosity", "humidity", "noise"]
    columns = ["label", "livingroom_table_noise"]
    for room in rooms:
        for sensor in sensors:
            column = room + "_" + sensor
            columns.append(column)
    minimal_df = select_columns(pivot_df.copy(), columns)
    minimal_df[["location", "activity"]] = minimal_df.apply(
        extract_location_and_activity, axis=1
    )
    minimal_df = minimal_df.fillna(method="ffill").fillna(method="bfill")
    return minimal_df


# Function to split DataFrame into features and labels
def get_feature_and_label(df, labels=["location", "location_int", "activity"]):
    """
    Split DataFrame into features and labels.

    Parameters:
    df (pandas.DataFrame): Input DataFrame.

    Returns:
    pandas.DataFrame, pandas.DataFrame: Features and labels.
    """
    existing_labels = [label for label in labels if label in df.columns]
    X = df.drop(columns=existing_labels)
    y = df[existing_labels]
    return X, y


# Function to balance data using SMOTE
def get_balanced_data(X, y, balancing_type="SINGLE", max_per_class=300):
    """
    Balance data using SMOTE.

    Parameters:
    X (pandas.DataFrame): Features.
    y (pandas.DataFrame): Labels.

    Returns:
    pandas.DataFrame, pandas.DataFrame: Balanced features and labels.
    """
    if balancing_type == "SINGLE":
        max_per_class = 150
        class_counts = Counter(y["activity"])
        sampling_strategy = {
            cls: max(count, max_per_class) for cls, count in class_counts.items()
        }
        try:
            smote = SMOTE(sampling_strategy=sampling_strategy)
            X_resampled, y_resampled = smote.fit_resample(X, y["activity"])
            X_resampled_df = pd.DataFrame(X_resampled, columns=X.columns)
            y_resampled_df = pd.DataFrame(y_resampled, columns=["activity"])
        except Exception:
            smote = SMOTE(k_neighbors=1, sampling_strategy=sampling_strategy)
            X_resampled, y_resampled = smote.fit_resample(X, y)
            X_resampled_df = pd.DataFrame(X_resampled, columns=X.columns)
            y_resampled_df = pd.DataFrame(y_resampled, columns=["activity"])
    else:
        y["mixed"] = y["location"] + "-_-" + y["activity"]
        max_per_class = 50
        class_counts = Counter(y["mixed"])
        sampling_strategy = {
            cls: max(count, max_per_class) for cls, count in class_counts.items()
        }
        smote = SMOTE(k_neighbors=1, sampling_strategy=sampling_strategy)
        X_resampled, y_resampled = smote.fit_resample(X, y["mixed"])
        X_resampled_df = pd.DataFrame(X_resampled, columns=X.columns)
        y_resampled_df = pd.DataFrame(y_resampled, columns=["mixed"])
        y_resampled_df[["location", "activity"]] = y_resampled_df["mixed"].str.split(
            "-_-", expand=True
        )
    return X_resampled_df, y_resampled_df


# Function to calculate evaluation metrics
def calculate_metrics(actual, predicted, labels=None):
    """
    Calculate machine learning metrics based on actual truth and predictions.

    Parameters:
    actual (array-like): True labels.
    predicted (array-like): Predicted labels.
    labels (list): List of labels.

    Returns:
    dict: Dictionary containing metrics.
    """
    report = classification_report(
        actual,
        predicted,
        labels=labels,
        output_dict=True,
    )
    # import ipdb
    # ipdb.set_trace()
    macro_f1 = round(report["macro avg"]["f1-score"], 2)
    macro_recall = round(report["macro avg"]["recall"], 2)
    macro_precision = round(report["macro avg"]["precision"], 2)
    return macro_f1, macro_recall, macro_precision


# Function to train and test and then get the evaluation_metrics
def model_train_test_score(
    model, X_train, X_test, y_train, y_test, label_sequence=None, mode="statistical"
) -> tuple:
    """
    Train a model on training data and calculate evaluation metrics on test data.

    Parameters:
    model (object): The machine learning model to train and evaluate.
    X_train (array-like): Features of the training data.
    X_test (array-like): Features of the test data.
    y_train (array-like): Labels of the training data.
    y_test (array-like): Labels of the test data.
    label_sequence (list, optional): Sequence of labels for confusion matrix (default is None).
    mode (str): either "probabilistic" or "statistical"

    Returns:
    object, dict: Trained model and evaluation metrics.
    """
    if mode == "probabilistic":
        y_pred = hmm_get_activity_classification(
            model, X_train, X_test, y_train, y_test
        )
    else:
        # Fit the model on training data
        model.fit(X_train, y_train)

        # Predict labels for test data
        y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    macro_averages = calculate_metrics(y_test, y_pred, labels=label_sequence)

    return model, macro_averages, y_pred


# Function to get decision tree structure
def get_decision_tree_structure(model, feature_names):
    """
    Get decision tree structure as text.

    Parameters:
    model (object): Trained decision tree model.
    feature_names (list): List of feature names.

    Returns:
    str: Decision tree structure as text.
    """
    tree_structure = export_text(model, feature_names=feature_names)
    return tree_structure


# Function to print evaluation metrics
def print_metrices(metrics):
    """
    Print evaluation metrics.

    Parameters:
    metrics (dict): Evaluation metrics.

    Returns:
    None
    """
    for metric in metrics:
        if metric == "labels":
            continue
        if "Confusion" in metric:
            print(f"{metric} | Sequence -> {metrics.get('labels')}\n")
            print(metrics[metric])
        elif "Classification" in metric:
            print(f"{metric}\n")
            print(metrics[metric])
        else:
            print(f"{metric: <12} - {metrics[metric] * 100:.2f} %")


def get_day_wise_group_df(grouped_daywise_data, group_ids, start_day, end_day):
    """
    Concatenates DataFrames corresponding to specific group IDs from a grouped DataFrame.

    Parameters:
    grouped_daywise_data (pandas GroupBy object): Grouped DataFrame by day-wise data.
    group_ids (list): List of group IDs to concatenate.
    start (int): Starting index of group IDs list.
    end (int): Ending index of group IDs list.

    Returns:
    pandas DataFrame: Merged DataFrame containing data for the specified group IDs.
    """

    # Initialize an empty list to store DataFrames for each group
    dfs = []

    # Iterate over each group ID in the specified range
    for group_name in group_ids[start_day:end_day]:
        # Get the DataFrame for the current group ID
        group_df = grouped_daywise_data.get_group(group_name)
        # Append the DataFrame to the list
        dfs.append(group_df)

    # Concatenate the DataFrames in the list
    grouped_df = pd.concat(dfs)

    # Reset index and return the merged grouped DataFrame
    return grouped_df


def validate_experiment(func):
    def wrapper(*args, **kwargs):
        func(*args, **kwargs)
        # response = input(f"Press 1 to {func.__name__}\n")
        # if response == "1":
        #     func(*args, **kwargs)

    return wrapper


def one_hot_encode(labels, prefix="is"):
    """
    Takes a pandas Series as input and returns a one-hot encoded DataFrame with a specified prefix.

    Parameters:
    labels (pd.Series or numpy array): The input labels to be one-hot encoded.
    prefix (str): The prefix to add to the column names.

    Returns:
    pd.DataFrame: One-hot encoded DataFrame.
    """
    # One-hot encode the Series with the specified prefix
    one_hot_df = pd.get_dummies(labels, prefix=prefix)

    return one_hot_df
