import argparse
import csv
import os
from pathlib import Path

from utils.constants import UNIVARIATE_ARCHIVE_NAMES as ARCHIVE_NAMES

from utils.utils import read_all_datasets
from utils.utils import transform_labels
from utils.utils import create_directory
from utils.utils import run_length_xps
from utils.utils import generate_results_csv

import utils
import numpy as np
import sys
import sklearn
from sklearn.model_selection import train_test_split


def read_blink_tsv(data_path, sequence_length, test_percentage=10.0):
    required_columns = {
        "Participant",
        "blink_type",
        "eye_openness_left_series",
        "eye_openness_right_series",
    }

    def parse_series(value, column_name, line_number):
        try:
            values = np.asarray(
                [
                    (
                        np.nan
                        if item.strip().upper() in {"", "NA", "NAN"}
                        else float(item.strip())
                    )
                    for item in value.split(",")
                ],
                dtype=np.float32,
            )
        except (AttributeError, ValueError) as error:
            raise ValueError(
                f"Invalid value in {column_name} on TSV line {line_number}"
            ) from error

        valid = np.isfinite(values)
        if not valid.any():
            raise ValueError(
                f"No numeric samples in {column_name} on TSV line {line_number}"
            )

        positions = np.arange(len(values))
        values[~valid] = np.interp(positions[~valid], positions[valid], values[valid])
        sample_positions = np.linspace(0, len(values) - 1, sequence_length)
        return np.interp(sample_positions, positions, values)

    if sequence_length < 1:
        raise ValueError("sequence_length must be greater than zero")
    if not 0 < test_percentage < 100:
        raise ValueError("test_percentage must be greater than 0 and less than 100")

    samples = []
    labels = []
    with Path(data_path).open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, delimiter="\t")
        missing_columns = required_columns.difference(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                "TSV is missing required columns: " + ", ".join(sorted(missing_columns))
            )

        for line_number, row in enumerate(reader, start=2):
            participant = (row["Participant"] or "").strip()
            label = (row["blink_type"] or "").strip()
            if not participant or not label:
                raise ValueError(
                    f"Missing Participant or blink_type on TSV line {line_number}"
                )

            left = parse_series(
                row["eye_openness_left_series"],
                "eye_openness_left_series",
                line_number,
            )
            right = parse_series(
                row["eye_openness_right_series"],
                "eye_openness_right_series",
                line_number,
            )
            samples.append(np.stack((left, right), axis=-1))
            labels.append(label)

    if not samples:
        raise ValueError("The TSV must contain at least one data row.")

    x_train, x_test, labels_train, labels_test = train_test_split(
        np.asarray(samples, dtype=np.float32),
        np.asarray(labels),
        test_size=test_percentage / 100,
        random_state=42,
        stratify=labels,
    )

    class_names = np.unique(labels_train)
    y_train, y_test = transform_labels(labels_train, labels_test)
    y_true = y_test.astype(np.int64)
    y_true_train = y_train.astype(np.int64)
    nb_classes = len(np.unique(np.concatenate((y_train, y_test))))

    encoder = sklearn.preprocessing.OneHotEncoder()
    encoder.fit(np.concatenate((y_train, y_test)).reshape(-1, 1))
    y_train = encoder.transform(y_train.reshape(-1, 1)).toarray()
    y_test = encoder.transform(y_test.reshape(-1, 1)).toarray()

    return (
        x_train,
        y_train,
        x_test,
        y_test,
        y_true,
        nb_classes,
        y_true_train,
        class_names,
    )


def prepare_data():
    x_train = datasets_dict[dataset_name][0]
    y_train = datasets_dict[dataset_name][1]
    x_test = datasets_dict[dataset_name][2]
    y_test = datasets_dict[dataset_name][3]

    nb_classes = len(np.unique(np.concatenate((y_train, y_test), axis=0)))

    # make the min to zero of labels
    y_train, y_test = transform_labels(y_train, y_test)

    # save orignal y because later we will use binary
    y_true = y_test.astype(np.int64)
    y_true_train = y_train.astype(np.int64)
    # transform the labels from integers to one hot vectors
    enc = sklearn.preprocessing.OneHotEncoder()
    enc.fit(np.concatenate((y_train, y_test), axis=0).reshape(-1, 1))
    y_train = enc.transform(y_train.reshape(-1, 1)).toarray()
    y_test = enc.transform(y_test.reshape(-1, 1)).toarray()

    if len(x_train.shape) == 2:  # if univariate
        # add a dimension to make it multivariate with one dimension
        x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
        x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

    return x_train, y_train, x_test, y_test, y_true, nb_classes, y_true_train, enc


def fit_classifier():
    input_shape = x_train.shape[1:]

    classifier = create_classifier(
        classifier_name, input_shape, nb_classes, output_directory
    )

    classifier.fit(x_train, y_train, x_test, y_test, y_true)


def create_classifier(
    classifier_name,
    input_shape,
    nb_classes,
    output_directory,
    verbose=False,
    build=True,
):
    if classifier_name == "nne":
        from classifiers import nne

        return nne.Classifier_NNE(output_directory, input_shape, nb_classes, verbose)
    if classifier_name == "inception":
        from classifiers import inception

        return inception.Classifier_INCEPTION(
            output_directory, input_shape, nb_classes, verbose, build=build
        )


def get_xp_val(xp):
    if xp == "batch_size":
        xp_arr = [16, 32, 128]
    elif xp == "use_bottleneck":
        xp_arr = [False]
    elif xp == "use_residual":
        xp_arr = [False]
    elif xp == "nb_filters":
        xp_arr = [16, 64]
    elif xp == "depth":
        xp_arr = [3, 9]
    elif xp == "kernel_size":
        xp_arr = [8, 64]
    else:
        raise Exception("wrong argument")
    return xp_arr


############################################### main
root_dir = "."
xps = [
    "use_bottleneck",
    "use_residual",
    "nb_filters",
    "depth",
    "kernel_size",
    "batch_size",
]

if sys.argv[1] == "InceptionTime":
    # run nb_iter_ iterations of Inception on the whole TSC archive
    classifier_name = "inception"
    archive_name = ARCHIVE_NAMES[0]
    nb_iter_ = 5

    datasets_dict = read_all_datasets(root_dir, archive_name)

    for iter in range(nb_iter_):
        print("\t\titer", iter)

        trr = ""
        if iter != 0:
            trr = "_itr_" + str(iter)

        tmp_output_directory = (
            root_dir
            + "/InceptionTime/results/"
            + classifier_name
            + "/"
            + archive_name
            + trr
            + "/"
        )

        for dataset_name in utils.constants.dataset_names_for_archive[archive_name]:
            print("\t\t\tdataset_name: ", dataset_name)

            x_train, y_train, x_test, y_test, y_true, nb_classes, y_true_train, enc = (
                prepare_data()
            )

            output_directory = tmp_output_directory + dataset_name + "/"

            temp_output_directory = create_directory(output_directory)

            if temp_output_directory is None:
                print("Already_done", tmp_output_directory, dataset_name)
                continue

            fit_classifier()

            print("\t\t\t\tDONE")

            # the creation of this directory means
            create_directory(output_directory + "/DONE")

    # run the ensembling of these iterations of Inception
    classifier_name = "nne"

    datasets_dict = read_all_datasets(root_dir, archive_name)

    tmp_output_directory = (
        root_dir
        + "/InceptionTime/results/"
        + classifier_name
        + "/"
        + archive_name
        + "/"
    )

    for dataset_name in utils.constants.dataset_names_for_archive[archive_name]:
        print("\t\t\tdataset_name: ", dataset_name)

        x_train, y_train, x_test, y_test, y_true, nb_classes, y_true_train, enc = (
            prepare_data()
        )

        output_directory = tmp_output_directory + dataset_name + "/"

        fit_classifier()

        print("\t\t\t\tDONE")

elif sys.argv[1] == "InceptionTime_xp":
    # this part is for running inception with the different hyperparameters
    # listed in the paper, on the whole TSC archive
    archive_name = "TSC"
    classifier_name = "inception"
    max_iterations = 5

    datasets_dict = read_all_datasets(root_dir, archive_name)

    for xp in xps:

        xp_arr = get_xp_val(xp)

        print("xp", xp)

        for xp_val in xp_arr:
            print("\txp_val", xp_val)

            kwargs = {xp: xp_val}

            for iter in range(max_iterations):

                trr = ""
                if iter != 0:
                    trr = "_itr_" + str(iter)
                print("\t\titer", iter)

                for dataset_name in utils.constants.dataset_names_for_archive[
                    archive_name
                ]:

                    output_directory = (
                        root_dir
                        + "/InceptionTime/results/"
                        + classifier_name
                        + "/"
                        + "/"
                        + xp
                        + "/"
                        + "/"
                        + str(xp_val)
                        + "/"
                        + archive_name
                        + trr
                        + "/"
                        + dataset_name
                        + "/"
                    )

                    print("\t\t\tdataset_name", dataset_name)
                    (
                        x_train,
                        y_train,
                        x_test,
                        y_test,
                        y_true,
                        nb_classes,
                        y_true_train,
                        enc,
                    ) = prepare_data()

                    # check if data is too big for this gpu
                    size_data = x_train.shape[0] * x_train.shape[1]

                    temp_output_directory = create_directory(output_directory)

                    if temp_output_directory is None:
                        print("\t\t\t\t", "Already_done")
                        continue

                    input_shape = x_train.shape[1:]

                    from classifiers import inception

                    classifier = inception.Classifier_INCEPTION(
                        output_directory,
                        input_shape,
                        nb_classes,
                        verbose=False,
                        build=True,
                        **kwargs,
                    )

                    classifier.fit(x_train, y_train, x_test, y_test, y_true)

                    # the creation of this directory means
                    create_directory(output_directory + "/DONE")

                    print("\t\t\t\t", "DONE")

    # we now need to ensemble each iteration of inception (aka InceptionTime)
    archive_name = ARCHIVE_NAMES[0]
    classifier_name = "nne"

    datasets_dict = read_all_datasets(root_dir, archive_name)

    tmp_output_directory = (
        root_dir
        + "/InceptionTime/results/"
        + classifier_name
        + "/"
        + archive_name
        + "/"
    )

    for xp in xps:
        xp_arr = get_xp_val(xp)
        for xp_val in xp_arr:

            clf_name = "inception/" + xp + "/" + str(xp_val)

            for dataset_name in utils.constants.dataset_names_for_archive[archive_name]:
                (
                    x_train,
                    y_train,
                    x_test,
                    y_test,
                    y_true,
                    nb_classes,
                    y_true_train,
                    enc,
                ) = prepare_data()

                output_directory = tmp_output_directory + dataset_name + "/"

                from classifiers import nne

                classifier = nne.Classifier_NNE(
                    output_directory, x_train.shape[1:], nb_classes, clf_name=clf_name
                )

                classifier.fit(x_train, y_train, x_test, y_test, y_true)

elif sys.argv[1] == "InceptionTime_kroumpas":
    parser = argparse.ArgumentParser(
        description="Train InceptionTime on a blink-classification TSV."
    )
    parser.add_argument("data_path", help="Path to the tab-separated input file")
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument(
        "--test-percentage",
        type=float,
        default=10.0,
        help="Percentage of all rows held out for testing (default: 10)",
    )
    parser.add_argument(
        "--model",
        default="inception",
        help="Model architecture to train",
    )
    parser.add_argument(
        "--output_dir",
        default=str(Path(root_dir) / "InceptionTime/results" / "blink_tsv"),
    )
    args = parser.parse_args(sys.argv[2:])
    if args.epochs < 1:
        parser.error("--epochs must be greater than zero")
    if not 0 < args.test_percentage < 100:
        parser.error("--test-percentage must be greater than 0 and less than 100")

    (
        x_train,
        y_train,
        x_test,
        y_test,
        y_true,
        nb_classes,
        _,
        class_names,
    ) = read_blink_tsv(
        args.data_path, args.sequence_length, args.test_percentage
    )

    output_directory = str((Path(args.output_dir) / args.model).resolve()) + os.sep
    os.makedirs(output_directory, exist_ok=True)

    from classifiers.inception import Classifier_INCEPTION, Classifier_OneDConv, Classifier_DilatedConv1D, Classifier_SeparableConv1D, Classifier_NoPoolInception

    classifier_class = {
        "inception": Classifier_INCEPTION,
        "onedconv": Classifier_OneDConv,
        "separableonedconv": Classifier_SeparableConv1D,
        "dilatedonedconv": Classifier_DilatedConv1D,
        "nopoolonedconv": Classifier_NoPoolInception,
    }[args.model]

    classifier = classifier_class(
        output_directory,
        x_train.shape[1:],
        nb_classes,
        verbose=True,
        num_epochs=args.epochs,
    )
    print(
        f"Training on {len(x_train)} samples; testing on {len(x_test)} "
        f"({args.test_percentage:g}% holdout); "
        f"classes: {', '.join(class_names)}"
    )
    print(f"Model: {args.model}; results: {output_directory}")
    classifier.fit(x_train, y_train, x_test, y_test, y_true)

elif sys.argv[1] == "run_length_xps":
    # this is to generate the archive for the length experiments
    run_length_xps(root_dir)

elif sys.argv[1] == "generate_results_csv":
    clfs = []
    itr = "-0-1-2-3-4-"
    inceptionTime = "nne/inception"
    # add InceptionTime: an ensemble of 5 Inception networks
    clfs.append(inceptionTime + itr)
    # add InceptionTime for each hyperparameter study
    for xp in xps:
        xp_arr = get_xp_val(xp)
        for xp_val in xp_arr:
            clfs.append(inceptionTime + "/" + xp + "/" + str(xp_val) + itr)
    df = generate_results_csv("results.csv", root_dir, clfs)
    print(df)
