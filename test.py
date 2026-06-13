from options.test_options import TestOptions
from data import CustomDataLoader
from models import create_model
from util.writer import Writer


def run_test(epoch=-1):
    print('Running Test')
    opt = TestOptions().parse()
    opt.serial_batches = True  # no shuffle
    print(f"test opt: {opt}")
    dataset = CustomDataLoader(opt)
    print(f"dataset: {dataset}")
    model = create_model(opt)
    writer = Writer(opt)
    # test
    writer.reset_counter()
    print(f"len(dataset): {len(dataset)}")
    for i, data in enumerate(dataset):
        model.set_input(data)
        ncorrect, nexamples = model.test()
        writer.update_counter(ncorrect, nexamples)
    writer.print_acc(epoch, writer.acc)
    return writer.acc


if __name__ == '__main__':
    run_test()
