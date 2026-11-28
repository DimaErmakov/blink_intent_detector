# resnet model
import keras
import numpy as np
import time

from utils.utils import save_logs
from utils.utils import calculate_metrics
from utils.utils import save_test_duration


class Classifier_INCEPTION:

    def __init__(
        self,
        output_directory,
        input_shape,
        num_classes,
        verbose=False,
        build=True,
        batch_size=64,
        num_filters=32,
        use_residual=True,
        use_bottleneck=True,
        depth=6,
        kernel_size=41,
        num_epochs=1500,
    ):

        self.output_directory = output_directory

        self.num_filters = num_filters
        self.use_residual = use_residual
        self.use_bottleneck = use_bottleneck
        self.depth = depth
        self.kernel_size = kernel_size - 1
        self.callbacks = None
        self.batch_size = batch_size
        self.bottleneck_size = 32
        self.num_epochs = num_epochs

        if build == True:
            self.model = self.build_model(input_shape, num_classes)
            if verbose == True:
                self.model.summary()
            self.verbose = verbose
            self.model.save_weights(self.output_directory + "model_init.weights.h5")

    def _inception_module(self, input_tensor, stride=1, activation="linear"):

        if self.use_bottleneck and int(input_tensor.shape[-1]) > 1:
            bottleneck_tensor = keras.layers.Conv1D(
                filters=self.bottleneck_size,
                kernel_size=1,
                padding="same",
                activation=activation,
                use_bias=False,
            )(input_tensor)
        else:
            bottleneck_tensor = input_tensor

        # kernel_sizes = [3, 5, 8, 11, 17]
        kernel_sizes = [self.kernel_size // (2**i) for i in range(3)]

        conv_branches = []

        for scale_idx in range(len(kernel_sizes)):
            conv_branches.append(
                keras.layers.Conv1D(
                    filters=self.num_filters,
                    kernel_size=kernel_sizes[scale_idx],
                    strides=stride,
                    padding="same",
                    activation=activation,
                    use_bias=False,
                )(bottleneck_tensor)
            )

        pooled_tensor = keras.layers.MaxPool1D(
            pool_size=3, strides=stride, padding="same"
        )(input_tensor)

        pool_conv_tensor = keras.layers.Conv1D(
            filters=self.num_filters,
            kernel_size=1,
            padding="same",
            activation=activation,
            use_bias=False,
        )(pooled_tensor)

        conv_branches.append(pool_conv_tensor)

        merged_tensor = keras.layers.Concatenate(axis=2)(conv_branches)
        merged_tensor = keras.layers.BatchNormalization()(merged_tensor)
        merged_tensor = keras.layers.Activation(activation="relu")(merged_tensor)
        return merged_tensor

    def _shortcut_layer(self, input_tensor, block_output):
        residual_branch = keras.layers.Conv1D(
            filters=int(block_output.shape[-1]),
            kernel_size=1,
            padding="same",
            use_bias=False,
        )(input_tensor)
        residual_branch = keras.layers.BatchNormalization()(residual_branch)

        fused_tensor = keras.layers.Add()([residual_branch, block_output])
        fused_tensor = keras.layers.Activation("relu")(fused_tensor)
        return fused_tensor

    def build_model(self, input_shape, num_classes):
        input_layer = keras.layers.Input(input_shape)

        feature_tensor = input_layer
        residual_input = input_layer

        for block_idx in range(self.depth):

            feature_tensor = self._inception_module(feature_tensor)

            if self.use_residual and block_idx % 3 == 2:
                feature_tensor = self._shortcut_layer(residual_input, feature_tensor)
                residual_input = feature_tensor

        pooled_features = keras.layers.GlobalAveragePooling1D()(feature_tensor)

        output_layer = keras.layers.Dense(num_classes, activation="softmax")(
            pooled_features
        )

        model = keras.models.Model(inputs=input_layer, outputs=output_layer)

        model.compile(
            loss="categorical_crossentropy",
            optimizer=keras.optimizers.Adam(),
            metrics=["accuracy"],
        )

        reduce_lr_callback = keras.callbacks.ReduceLROnPlateau(
            monitor="loss", factor=0.5, patience=50, min_lr=0.0001
        )

        checkpoint_path = self.output_directory + "best_model.keras"

        checkpoint_callback = keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path, monitor="loss", save_best_only=True
        )

        self.callbacks = [reduce_lr_callback, checkpoint_callback]

        return model

    def fit(self, x_train, y_train, x_val, y_val, y_true, plot_test_acc=False):
        # if len(tf.config.list_physical_devices("GPU")) == 0:
        #     print("error no gpu")
        #     exit()
        # x_val and y_val are only used to monitor the test loss and NOT for training

        if self.batch_size is None:
            mini_batch_size = int(min(x_train.shape[0] / 10, 16))
        else:
            mini_batch_size = self.batch_size

        start_time = time.time()

        if plot_test_acc:

            history = self.model.fit(
                x_train,
                y_train,
                batch_size=mini_batch_size,
                epochs=self.num_epochs,
                verbose=self.verbose,
                validation_data=(x_val, y_val),
                callbacks=self.callbacks,
            )
        else:

            history = self.model.fit(
                x_train,
                y_train,
                batch_size=mini_batch_size,
                epochs=self.num_epochs,
                verbose=self.verbose,
                callbacks=self.callbacks,
            )

        elapsed_time = time.time() - start_time

        self.model.save(self.output_directory + "last_model.hdf5")

        y_pred = self.predict(
            x_val, y_true, x_train, y_train, y_val, return_df_metrics=False
        )

        # save predictions
        np.save(self.output_directory + "y_pred.npy", y_pred)

        # convert the predicted from binary to integer
        y_pred = np.argmax(y_pred, axis=1)

        metrics_df = save_logs(
            self.output_directory,
            history,
            y_pred,
            y_true,
            elapsed_time,
            plot_test_acc=plot_test_acc,
        )

        keras.backend.clear_session()

        return metrics_df

    def predict(self, x_test, y_true, x_train, y_train, y_test, return_df_metrics=True):
        start_time = time.time()
        best_model_path = self.output_directory + "best_model.keras"
        best_model = keras.models.load_model(best_model_path)
        y_pred = best_model.predict(x_test, batch_size=self.batch_size)
        if return_df_metrics:
            y_pred = np.argmax(y_pred, axis=1)
            metrics_df = calculate_metrics(y_true, y_pred, 0.0)
            return metrics_df
        else:
            test_duration = time.time() - start_time
            save_test_duration(
                self.output_directory + "test_duration.csv", test_duration
            )
            return y_pred


class Classifier_OneDConv(Classifier_INCEPTION):

    def _inception_module(self, input_tensor, stride=1, activation="linear"):
        if self.use_bottleneck and int(input_tensor.shape[-1]) > 1:
            bottleneck_tensor = keras.layers.Conv1D(
                filters=self.bottleneck_size,
                kernel_size=1,
                padding="same",
                activation=activation,
                use_bias=False,
            )(input_tensor)
        else:
            bottleneck_tensor = input_tensor

        conv_tensor = keras.layers.Conv1D(
            filters=self.num_filters * 4,
            kernel_size=max(1, self.kernel_size // 2),
            strides=stride,
            padding="same",
            activation=activation,
            use_bias=False,
        )(bottleneck_tensor)
        conv_tensor = keras.layers.BatchNormalization()(conv_tensor)
        conv_tensor = keras.layers.Activation(activation="relu")(conv_tensor)
        return conv_tensor


# NOTE: each subclass keeps the outer Classifier_INCEPTION architecture
# (build_model, residual _shortcut_layer every 3 blocks,
# GlobalAveragePooling1D, Dense softmax, optimizer, and callbacks) and overrides _inception_module
class Classifier_NoPoolInception(Classifier_INCEPTION):
    """Inception block without the MaxPool1D branch.
    Removes only the MaxPool1D + 1x1 Conv1D branch, keeping the 3 multi-scale Conv1D branches
    """

    def _inception_module(self, input_tensor, stride=1, activation="linear"):
        if self.use_bottleneck and int(input_tensor.shape[-1]) > 1:
            bottleneck_tensor = keras.layers.Conv1D(
                filters=self.bottleneck_size,
                kernel_size=1,
                padding="same",
                activation=activation,
                use_bias=False,
            )(input_tensor)
        else:
            bottleneck_tensor = input_tensor

        kernel_sizes = [max(1, self.kernel_size // (2**i)) for i in range(3)]
        conv_branches = [
            keras.layers.Conv1D(
                filters=self.num_filters,
                kernel_size=kernel_len,
                strides=stride,
                padding="same",
                activation=activation,
                use_bias=False,
            )(bottleneck_tensor)
            for kernel_len in kernel_sizes
        ]

        merged_tensor = keras.layers.Concatenate(axis=2)(conv_branches)
        merged_tensor = keras.layers.BatchNormalization()(merged_tensor)
        merged_tensor = keras.layers.Activation("relu")(merged_tensor)
        return merged_tensor


class Classifier_SeparableConv1D(Classifier_INCEPTION):
    """Replaces the multi-branch block with a single SeparableConv1D layer instead of a standard Conv1D
    Instead of computing 3 separate multi-scale Conv1D layers and a pooling branch and concatenating them
    (4 * num_filters channels), it uses one SeparableConv1D outputting num_filters * 4
    channels at a single kernel size (max(1, self.kernel_size // 2))
    """

    def _inception_module(self, input_tensor, stride=1, activation="linear"):
        if self.use_bottleneck and int(input_tensor.shape[-1]) > 1:
            bottleneck_tensor = keras.layers.Conv1D(
                filters=self.bottleneck_size,
                kernel_size=1,
                padding="same",
                activation=activation,
                use_bias=False,
            )(input_tensor)
        else:
            bottleneck_tensor = input_tensor

        conv_tensor = keras.layers.SeparableConv1D(
            filters=self.num_filters * 4,
            kernel_size=max(1, self.kernel_size // 2),
            strides=stride,
            padding="same",
            activation=activation,
            use_bias=False,
        )(bottleneck_tensor)
        conv_tensor = keras.layers.BatchNormalization()(conv_tensor)
        conv_tensor = keras.layers.Activation("relu")(conv_tensor)
        return conv_tensor


class Classifier_DilatedConv1D(Classifier_INCEPTION):
    """Multi-receptive-field replacement using parallel dilated 1D convolutions.
    switches from shrinking kernel sizes (kernel_size // 2**i) to a fixed base_k with exponential dilation_rate=2**i, so 1, 2, 4
    """

    def _inception_module(self, input_tensor, stride=1, activation="linear"):
        if self.use_bottleneck and int(input_tensor.shape[-1]) > 1:
            bottleneck_tensor = keras.layers.Conv1D(
                filters=self.bottleneck_size,
                kernel_size=1,
                padding="same",
                activation=activation,
                use_bias=False,
            )(input_tensor)
        else:
            bottleneck_tensor = input_tensor

        base_kernel_size = max(3, min(15, self.kernel_size // 4))
        dilated_branches = [
            keras.layers.Conv1D(
                filters=self.num_filters,
                kernel_size=base_kernel_size,
                strides=stride,
                dilation_rate=2**dilation_exp,
                padding="same",
                activation=activation,
                use_bias=False,
            )(bottleneck_tensor)
            for dilation_exp in range(3)
        ]

        merged_tensor = keras.layers.Concatenate(axis=2)(dilated_branches)
        merged_tensor = keras.layers.BatchNormalization()(merged_tensor)
        merged_tensor = keras.layers.Activation("relu")(merged_tensor)
        return merged_tensor
