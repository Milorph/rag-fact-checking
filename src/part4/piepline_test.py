from common import resource_manager
from main import pipeline, Result
import pandas as pd
import warnings


warnings.filterwarnings('ignore', category=RuntimeWarning)

testset = resource_manager.load_resource('final_test.p')
total = len(testset)

try:

    current_status = resource_manager.load_resource('final_test_status.p')

    last_index = current_status['index']
    total_correct = current_status['total_correct']
    predict_matrix = current_status['predict_matrix']

    print(f'Resume from {last_index}th row, accuracy={100*total_correct/(last_index+1)}')

except:

    print('No previous history')

    last_index = 0
    total_correct = 0
    predict_matrix = dict()

    for r1 in Result:

        predict_matrix[r1.name] = dict()

        for r2 in Result:

            predict_matrix[r1.name][r2.name] = 0

    predict_matrix = pd.DataFrame(predict_matrix)

for i in range(last_index, total):

    row = testset.iloc[i]
    truth = Result.convert(row['answer'])

    print('='*100)
    print(f'Claim {i+1}/{total}\n')

    try:

        result = pipeline(query=row['input'])
        
    except:

        print(f'Error at {i} th row')

        current_status = {
            'index': i,
            'total_correct': total_correct,
            'predict_matrix': predict_matrix
        }
        resource_manager.save_resource(current_status, 'final_test_status.p')

        break

    predict_matrix[truth.name][result.name] += 1
    
    correct = truth == result
    total_correct += 1 if correct else 0
    
    print(f'\ncorrect: {correct} :: predict: {result} | True: {truth}')
    print(f'accuracy for now: {100*total_correct/(i+1)} ({total_correct}/{i+1})')

    print('='*100+'\n')

print(f'final accuracy: {100*total_correct/(total)} ({total_correct}/{total})')
print('predict matrix')
print(predict_matrix)

current_status = {
    'index': i,
    'total_correct': total_correct,
    'predict_matrix': predict_matrix
}
resource_manager.save_resource(current_status, 'final_test_status.p')