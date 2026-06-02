from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC

def train_random_forest(X_train, y_train):
    print("Training Random Forest (verbose mode enabled)...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, verbose=2)
    rf.fit(X_train, y_train)
    return rf

def train_xgboost(X_train, y_train):
    print("Training XGBoost (verbose mode enabled)...")
    xgb = XGBClassifier(n_estimators=100, random_state=42, verbosity=2)
    xgb.fit(X_train, y_train)
    return xgb

def train_svm(X_train, y_train):
    print("Training Support Vector Machine (verbose mode enabled)...")
    svm = SVC(verbose=True)
    svm.fit(X_train, y_train)
    return svm

def train_neural_network(X_train_scaled, y_train):
    print("Training TensorFlow Neural Network with Gene Attention Layer...")
    
    # We must import inside the function to avoid macOS segmentation fault at load time
    import tensorflow as tf
    tf.keras.backend.clear_session()

    # Define Input
    input_features = X_train_scaled.shape[1]
    inputs = tf.keras.Input(shape=(input_features,))
    
    # 1. Gene Attention Layer
    # This dense layer learns to assign a weight to each feature
    attention_probs = tf.keras.layers.Dense(
        input_features, 
        activation='softmax', 
        name='attention_weights'
    )(inputs)
    
    # Multiply the original features by the learned attention weights
    attention_mul = tf.keras.layers.Multiply()([inputs, attention_probs])

    # 2. Standard MLP Architecture
    dense_1 = tf.keras.layers.Dense(128, activation='relu')(attention_mul)
    dense_2 = tf.keras.layers.Dense(64, activation='relu')(dense_1)
    outputs = tf.keras.layers.Dense(1, activation='sigmoid')(dense_2)

    # Compile the model
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # Early Stopping Callback
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )

    # Train
    model.fit(
        X_train_scaled,
        y_train,
        epochs=100,  # Increased from 20 to 100, allowing EarlyStopping to control it
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1
    )

    return model
