import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
import warnings
warnings.filterwarnings("ignore")


def main(args):
    # read data
    df = get_data(args.input_data)

    cleaned_data = clean_data(df)

    normalized_data = normalize_data(cleaned_data)

    encoded_data = encode_data(normalized_data)
    
    output_df = encoded_data.to_csv((Path(args.output_data) / "stroke.csv"), index = False)

# function that reads the data
def get_data(path):
    df = pd.read_csv(path)    
    return df

# function that removes missing values
def clean_data(df):
    df = df.dropna()
    return df


# function that normalizes the data
def normalize_data(df):
    scaler = StandardScaler()
    num_cols = ['age', 'avg_glucose_level', 'bmi']
    df.loc[:, num_cols] = scaler.fit_transform(df[num_cols])
    return df



# function that encodes the categorical variables
def encode_data(df):
    encoder = OneHotEncoder(drop='first', sparse_output=False)
    cat_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
    encoded = encoder.fit_transform(df[cat_cols])
    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(cat_cols), index=df.index)
    df = df.drop(columns=cat_cols)
    df = pd.concat([df, encoded_df], axis=1)
    return df


def parse_args():
    # setup arg parser
    parser = argparse.ArgumentParser()

    # add arguments
    parser.add_argument("--input_data", dest='input_data',
                        type=str)
    parser.add_argument("--output_data", dest='output_data',
                        type=str)

    # parse args
    args = parser.parse_args()

    # return args
    return args

# run script
if __name__ == "__main__":
    # add space in logs
    print("\n\n")
    print("*" * 60)

    # parse args
    args = parse_args()

    # run main function
    main(args)

    # add space in logs
    print("*" * 60)
    print("\n\n")