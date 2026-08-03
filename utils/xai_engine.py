import tensorflow as tf
import numpy as np
import cv2
import logging

# Configure enterprise logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def generate_gradcam_overlay(model, img_array, intensity=0.5, res=224):
    """
    Computes the Grad-CAM thermal matrix.
    Upgraded with a robust manual-feed pipeline to bypass Keras nested graph bugs.
    """
    try:
        # 1. Check for Nested Transfer Learning Model (Russian Nesting Doll)
        base_model = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model):
                base_model = layer
                break
        
        inputs = tf.cast(img_array, tf.float32)
        
        if base_model:
            # --- ROBUST NESTED MODE (Bypasses Keras Graph Bugs) ---
            logging.info("Nested model detected. Using robust manual-feed gradient extraction.")
            base_index = model.layers.index(base_model)
            head_layers = model.layers[base_index+1:]
            
            with tf.GradientTape() as tape:
                # Pass image through the pre-trained 'eyes'
                conv_outputs = base_model(inputs, training=False)
                tape.watch(conv_outputs)
                
                # Pass features manually through the custom 'brain' layers
                x = conv_outputs
                for layer in head_layers:
                    x = layer(x, training=False)
                predictions = x
                
                pred_idx = tf.argmax(predictions[0])
                loss = predictions[:, pred_idx]
            
            grads = tape.gradient(loss, conv_outputs)
            
        else:
            # --- STANDARD MODE (For flat custom CNNs) ---
            logging.info("Standard flat model detected.")
            last_conv_layer_name = None
            for layer in reversed(model.layers):
                if isinstance(layer, tf.keras.layers.Conv2D) or 'conv' in layer.name.lower():
                    last_conv_layer_name = layer.name
                    break
                    
            grad_model = tf.keras.models.Model(
                inputs=[model.inputs],
                outputs=[model.get_layer(last_conv_layer_name).output, model.output]
            )
            
            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(inputs, training=False)
                pred_idx = tf.argmax(predictions[0])
                loss = predictions[:, pred_idx]
                
            grads = tape.gradient(loss, conv_outputs)

        # --- COMMON HEATMAP GENERATION ---
        # Pool gradients and multiply by feature map
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Apply ReLU (Keep only positive influence) and Normalize
        heatmap = tf.maximum(heatmap, 0.0) / (tf.reduce_max(heatmap) + 1e-10)
        heatmap = heatmap.numpy()

        # Resize and apply thermal colors
        heatmap_resized = cv2.resize(heatmap, (res, res))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        color_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        color_heatmap = cv2.cvtColor(color_heatmap, cv2.COLOR_BGR2RGB)

        # Superimpose the heatmap over the original leaf
        original_img = img_array[0]
        if np.max(original_img) <= 1.0:
            original_img = np.uint8(255 * original_img)
        else:
            original_img = np.uint8(original_img)

        superimposed = cv2.addWeighted(original_img, 1.0 - intensity, color_heatmap, intensity, 0)
        return color_heatmap, superimposed

    except Exception as e:
        logging.error(f"XAI Engine Failure: {str(e)}")
        return None, None