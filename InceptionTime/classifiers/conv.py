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
        nb_classes,
        verbose=False,
        build=True,
        batch_size=64,
        nb_filters=32,
        use_residual=True,
        use_bottleneck=True,
        depth=6,
        kernel_size=41,
        nb_epochs=1500,
    ):

        self.output_directory = output_directory

        self.nb_filters = nb_filters
        self.use_residual = use_residual
        self.use_bottleneck = use_bottleneck
        self.depth = depth
        self.kernel_size = kernel_size
        self.callbacks = None
        self.batch_size = batch_size
        self.bottleneck_size = 32
        self.nb_epochs = nb_epochs

        if build == True:
            self.model = self.build_model(input_shape, nb_classes)
            if verbose == True:
                self.model.summary()
            self.verbose = verbose
            self.model.save_weights(self.output_directory + "model_init.weights.h5")

    def _conv_block(self, input_tensor, stride=1):
        x = keras.layers.Conv1D(
            filters=self.nb_filters,
            kernel_size=self.kernel_size,
            strides=stride,
            padding="same",
            use_bias=False,
        )(input_tensor)
        x = keras.layers.BatchNormalization()(x)
        return keras.layers.Activation("relu")(x)

    def _shortcut_layer(self, input_tensor, out_tensor):
        shortcut_y = keras.layers.Conv1D(
            filters=int(out_tensor.shape[-1]),
            kernel_size=1,
            padding="same",
            use_bias=False,
        )(input_tensor)
        shortcut_y = keras.layers.BatchNormalization()(shortcut_y)

        x = keras.layers.Add()([shortcut_y, out_tensor])
        x = keras.layers.Activation("relu")(x)
        return x

    def build_model(self, input_shape, nb_classes):
        input_layer = keras.layers.Input(input_shape)

        x = input_layer
        input_res = input_layer

        for d in range(self.depth):

            x = self._conv_block(x)

            if self.use_residual and d % 3 == 2:
                x = self._shortcut_layer(input_res, x)
                input_res = x

        gap_layer = keras.layers.GlobalAveragePooling1D()(x)

        output_layer = keras.layers.Dense(nb_classes, activation="softmax")(gap_layer)

        model = keras.models.Model(inputs=input_layer, outputs=output_layer)

        model.compile(
            loss="categorical_crossentropy",
            optimizer=keras.optimizers.Adam(),
            metrics=["accuracy"],
        )

        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor="loss", factor=0.5, patience=50, min_lr=0.0001
        )

        file_path = self.output_directory + "best_model.keras"

        model_checkpoint = keras.callbacks.ModelCheckpoint(
            filepath=file_path, monitor="loss", save_best_only=True
        )

        self.callbacks = [reduce_lr, model_checkpoint]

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

            hist = self.model.fit(
                x_train,
                y_train,
                batch_size=mini_batch_size,
                epochs=self.nb_epochs,
                verbose=self.verbose,
                validation_data=(x_val, y_val),
                callbacks=self.callbacks,
            )
        else:

            hist = self.model.fit(
                x_train,
                y_train,
                batch_size=mini_batch_size,
                epochs=self.nb_epochs,
                verbose=self.verbose,
                callbacks=self.callbacks,
            )

        duration = time.time() - start_time

        self.model.save(self.output_directory + "last_model.hdf5")

        y_pred = self.predict(
            x_val, y_true, x_train, y_train, y_val, return_df_metrics=False
        )

        # save predictions
        np.save(self.output_directory + "y_pred.npy", y_pred)

        # convert the predicted from binary to integer
        y_pred = np.argmax(y_pred, axis=1)

        df_metrics = save_logs(
            self.output_directory,
            hist,
            y_pred,
            y_true,
            duration,
            plot_test_acc=plot_test_acc,
        )

        keras.backend.clear_session()

        return df_metrics

    def predict(self, x_test, y_true, x_train, y_train, y_test, return_df_metrics=True):
        start_time = time.time()
        model_path = self.output_directory + "best_model.keras"
        # model_path = self.output_directory + "best_model.hdf5" #TODO
        model = keras.models.load_model(model_path)
        y_pred = model.predict(x_test, batch_size=self.batch_size)
        if return_df_metrics:
            y_pred = np.argmax(y_pred, axis=1)
            df_metrics = calculate_metrics(y_true, y_pred, 0.0)
            return df_metrics
        else:
            test_duration = time.time() - start_time
            save_test_duration(
                self.output_directory + "test_duration.csv", test_duration
            )
            return y_pred


# explain inception and nne


class Classifier_OneDConv:

    def __init__(
        self,
        output_directory,
        input_shape,
        nb_classes,
        verbose=False,
        build=True,
        batch_size=64,
        nb_filters=32,
        use_residual=True,
        use_bottleneck=True,
        depth=6,
        kernel_size=41,
        nb_epochs=1500,
    ):
        pass


# TODO

# analyze the effect of the inception module.
# If you replace this module with a simpler block,
# do you see a performance drop in your application?
# You can choose any block, but the easiest would be using 1D convolutions
