import os
print('ESA_FINISHED' if os.path.isfile('/content/esa.done') else 'ESA_RUNNING')
