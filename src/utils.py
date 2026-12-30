
def build_rolling_windows(df, units, rep_feat, window_size):
  X, y = [], []
  
  for uid in units :
    unit_data = df[df['unit_number'] == uid].sort_values ('time_in_cycles')

    features = unit_data[rep_feat].values
    rul = unit_data['RUL'].values

    for start in range (len(unit_data) - window_size + 1) :
      end = start + window_size
      X.append(features[start:end])
      y.append(rul[end - 1])
  return np.array(X, dtype= np.float32), np.array(y, dtype= np.float32)


def build_test_windows(df, rep_feat, window_size):
    X, y = [], []

    for unit_id in df['unit_number'].unique():
        unit_data = df[df['unit_number'] == unit_id].sort_values('time_in_cycles')

        features = unit_data[rep_feat].values
        rul = unit_data['RUL'].values

        X_test.append(features[-window_size:])
        y_test.append(rul[-1])                 

    return np.array(X, dtype= np.float32) ,np.array(y, dtype= np.float32)



