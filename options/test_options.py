from .base_options import BaseOptions


class TestOptions(BaseOptions):
    def initialize(self):
        BaseOptions.initialize(self)
        self.parser.add_argument('--results_dir', type=str, default='./results/', help='saves results here.')
        # self.parser.add_argument('--phase', type=str, default='test', help='train, val, test, etc')
        # self.parser.add_argument('--num_test', type=int, default=50, help='how many test images to run')
        # self.parser.add_argument('--ncf', type=int, nargs='+', default=[64, 128, 256, 256], help='number of features in each convolutional layer')
        # self.parser.add_argument('--pool_res', type=int, nargs='+', default=[600, 450, 300, 180], help='number of pooling layers')
        # self.parser.add_argument('--resblocks', type=int, default=1, help='number of residual blocks')
        self.parser.add_argument('--phase', type=str, default='test', help='train, val, test, etc')
        self.parser.add_argument('--which_epoch', type=str, default='latest', help='which epoch to load? set to latest to use latest cached model')
        self.parser.add_argument('--num_aug', type=int, default=1, help='# of augmentation files')
        self.isTrain = False