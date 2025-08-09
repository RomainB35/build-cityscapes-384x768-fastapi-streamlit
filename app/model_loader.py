import tensorflow as tf
from keras.saving import register_keras_serializable

@register_keras_serializable()
def mean_iou(y_true, y_pred):
    y_true = tf.squeeze(y_true, axis=-1)
    y_pred = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
    num_classes = 8
    iou_list = []

    for i in range(num_classes):
        y_true_i = tf.equal(y_true, i)
        y_pred_i = tf.equal(y_pred, i)
        intersection = tf.reduce_sum(tf.cast(y_true_i & y_pred_i, tf.float32))
        union = tf.reduce_sum(tf.cast(y_true_i | y_pred_i, tf.float32))
        iou = tf.math.divide_no_nan(intersection, union)
        iou_list.append(iou)
    return tf.reduce_mean(iou_list)

@register_keras_serializable()
def dice_coef(y_true, y_pred):
    y_true = tf.squeeze(y_true, axis=-1)
    y_pred = tf.argmax(y_pred, axis=-1, output_type=tf.int32)

    y_true_flat = tf.reshape(y_true, [-1])
    y_pred_flat = tf.reshape(y_pred, [-1])

    dice_list = []
    num_classes = 8
    for i in range(num_classes):
        y_true_c = tf.cast(tf.equal(y_true_flat, i), tf.float32)
        y_pred_c = tf.cast(tf.equal(y_pred_flat, i), tf.float32)
        intersection = tf.reduce_sum(y_true_c * y_pred_c)
        dice = (2. * intersection) / (tf.reduce_sum(y_true_c) + tf.reduce_sum(y_pred_c) + 1e-8)
        dice_list.append(dice)
    return tf.reduce_mean(dice_list)


def load_segmentation_model(model_path: str):
    return tf.keras.models.load_model(
        model_path,
        custom_objects={
            "mean_iou": mean_iou,
            "dice_coef": dice_coef
        }
    )

