from .base_options import BaseOptions


class TrainOptions(BaseOptions):
    def initialize(self):
        BaseOptions.initialize(self)
        self.parser.add_argument('--no_vis', action='store_true', help='will not use tensorboard')
        self.parser.add_argument('--num_aug', type=int, default=10, help='# of augmentation files')
        self.parser.add_argument('--verbose_plot', action='store_true', help='plots network weights, etc.')
        self.parser.add_argument('--run_test_freq', type=int, default=1, help='frequency of running test in training script')

        self.parser.add_argument('--which_epoch', type=str, default='latest', help='which epoch to load? set to latest to use latest cached model')
        self.parser.set_defaults(phase='train')
        self.isTrain = True