import os


def main(
        english_mnist_path: tuple[str, str, str, str],
        kannada_mnist_path: tuple[str, str],
        output_dir: str
) -> None:
    """
    A method to convert the english and kannada MNIST dataset into numpy arrays.
    :param english_mnist_path: Tuple of paths to the english MNIST dataset (train, validation, test).
    :param kannada_mnist_path: Tuple of paths to the kannada MNIST dataset (train, validation, tests).
    :param output_dir: The output directory to save the numpy arrays.
    """
    import numpy as np
    from pandas import read_csv
    import struct
    from array import array
    # import shutil
    from logging import getLogger

    logger = getLogger(__name__)

    class MnistDataloader(object):
        def __init__(
                self,
                training_images_filepath: str,
                training_labels_filepath: str,
                test_images_filepath: str,
                test_labels_filepath: str,
        ):
            self.training_images_filepath = training_images_filepath
            self.training_labels_filepath = training_labels_filepath
            self.test_images_filepath = test_images_filepath
            self.test_labels_filepath = test_labels_filepath

        @staticmethod
        def read_images_labels(images_filepath, labels_filepath):
            labels = []
            with open(labels_filepath, 'rb') as file:
                magic, size = struct.unpack(">II", file.read(8))
                if magic != 2049:
                    raise ValueError('Magic number mismatch, expected 2049, got {}'.format(magic))
                labels = array("B", file.read())

            with open(images_filepath, 'rb') as file:
                magic, size, rows, cols = struct.unpack(">IIII", file.read(16))
                if magic != 2051:
                    raise ValueError('Magic number mismatch, expected 2051, got {}'.format(magic))
                image_data = array("B", file.read())
            images = []
            for i in range(size):
                images.append([0] * rows * cols)
            for i in range(size):
                img = np.array(image_data[i * rows * cols:(i + 1) * rows * cols])
                img = img.reshape(28, 28)
                images[i][:] = img

            return np.array(images), np.array(labels)

        def load_data(self):
            x_train, y_train = self.read_images_labels(self.training_images_filepath, self.training_labels_filepath)
            x_test, y_test = self.read_images_labels(self.test_images_filepath, self.test_labels_filepath)
            return (x_train, y_train), (x_test, y_test)

    assert len(english_mnist_path) == 4
    loader = MnistDataloader(
        training_images_filepath=english_mnist_path[0],
        training_labels_filepath=english_mnist_path[1],
        test_images_filepath=english_mnist_path[0],
        test_labels_filepath=english_mnist_path[1],
    )
    (eng_x_train, eng_y_train), (eng_x_test, eng_y_test) = loader.load_data()
    print("✔ Loaded English MNIST")
    assert eng_x_train.shape[0] == eng_y_train.shape[0], "Inconsistent number of images in English MNIST dataset"

    # save to another directory
    if os.path.exists(output_dir):
        logger.warning("The output directory {} already exists.".format(output_dir))
    else:
        os.makedirs(output_dir)

    english_output_path = os.path.join(output_dir, 'english_mnist')
    if not os.path.exists(english_output_path):
        os.makedirs(english_output_path)

    structured_dtype = np.dtype([
        ('img', np.float32, (28, 28)),
        ('digit', np.uint8),
        ('language', 'U10')  # Unicode string field of max 10 chars
    ])

    # empty structured array
    eng_train_combined = np.empty(eng_x_train.shape[0], dtype=structured_dtype)
    eng_test_combined = np.empty(eng_x_test.shape[0], dtype=structured_dtype)

    # add data
    eng_train_combined['img'] = eng_x_train
    eng_train_combined['digit'] = eng_y_train
    eng_train_combined['language'] = 'English'

    eng_test_combined['img'] = eng_x_test
    eng_test_combined['digit'] = eng_y_test
    eng_test_combined['language'] = 'English'

    # save both arrays to train and test respectively
    np.save(os.path.join(english_output_path, "train.npy"), eng_train_combined)
    np.save(os.path.join(english_output_path, "test.npy"), eng_test_combined)
    print("✔ Saved English MNIST")

    kannada_output_path = os.path.join(output_dir, 'kannada_mnist')
    if not os.path.exists(kannada_output_path):
        os.makedirs(kannada_output_path)

    kannada_train_df = read_csv(kannada_mnist_path[0])
    kannada_test_df = read_csv(kannada_mnist_path[1])
    print("✔ Loaded Kannada MNIST")

    kannada_img_train = kannada_train_df.drop('label', axis=1).to_numpy().reshape(-1, 28, 28)
    kannada_label_train = kannada_train_df['label'].to_numpy()

    kannada_img_test = kannada_test_df.drop('label', axis=1).to_numpy().reshape(-1, 28, 28)
    kannada_label_test = kannada_test_df['label'].to_numpy()

    assert kannada_img_train.shape[0] == kannada_label_train.shape[
        0], "Inconsistent number of images and labels in Kannada MNIST"

    # create empty structured arrays
    kan_train_combined = np.empty(kannada_img_train.shape[0], dtype=structured_dtype)
    kan_test_combined = np.empty(kannada_img_test.shape[0], dtype=structured_dtype)

    # populate
    kan_train_combined['img'] = kannada_img_train
    kan_train_combined['digit'] = kannada_label_train
    kan_train_combined['language'] = 'Kannada'

    kan_test_combined['img'] = kannada_img_test
    kan_test_combined['digit'] = kannada_label_test
    kan_test_combined['language'] = 'Kannada'

    # save both arrays
    np.save(os.path.join(kannada_output_path, "train.npy"), kan_train_combined)
    np.save(os.path.join(kannada_output_path, "test.npy"), kan_test_combined)
    print("✔ Saved Kannada MNIST")
    print()

    # combine english and kannada
    train_combined_np = np.concatenate([eng_train_combined, kan_train_combined], axis=0)
    test_combined_np = np.concatenate([eng_test_combined, kan_test_combined], axis=0)

    combined = os.path.join(output_dir, 'combined')
    os.makedirs(combined, exist_ok=True)
    np.save(os.path.join(combined, 'train.npy'), train_combined_np)
    np.save(os.path.join(combined, 'test.npy'), test_combined_np)



if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--english_mnist_path', nargs=4, type=str, required=True)
    parser.add_argument('--kannada_mnist_path', nargs=2, type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    args = parser.parse_args()

    english_path = tuple(os.path.expanduser(p) for p in args.english_mnist_path)
    kannada_path = tuple(os.path.expanduser(p) for p in args.kannada_mnist_path)

    assert len(english_path) == 4, "Need 4 English MNIST paths, Train Images, Train Labels, Test Images, Test Labels"
    assert len(kannada_path) == 2, "Need 2 Kannada MNIST paths, Train CSV, Test CSV"

    # Convert to tuples before passing
    main(
        english_mnist_path=tuple(english_path),
        kannada_mnist_path=tuple(kannada_path),
        output_dir=args.output_dir
    )
